#pragma once
// L3 PodGraph-v2 Overflow-Proof AVX2 INT8/S16 Backend (zero global state).
// Implements IModel with:
//   - QLayerS16 (int16 inputs [-32767, 32767] x int8 per-channel weights [-127, 127]) for raw continuous inputs
//   - QLayerU8  (uint8 inputs [0, 127] x int8 weights [-127, 127]) -> maddubs pair sum strictly in [-32258, 32258]
//     (mathematically zero int16 saturation overflow, widened immediately to int32)
//   - Fast evalValue() and single-side evalSidePolicy() (skips unused opponent/value/scorer heads)
//   - Loads `.pgv2q` binary files OR embedded byte buffers (for <100k UTF-16 CodinGame packing).
#include "../geometry/features_v2.hpp"
#include "model.hpp"
#include "podgraph_v2_backend.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <immintrin.h>
#include <new>
#include <vector>

namespace mpr {
namespace pgv2q {

__attribute__((always_inline)) inline __m256i broadcastU32(const void *ptr) {
    int v;
    std::memcpy(&v, ptr, 4);
    return _mm256_set1_epi32(v);
}

template <bool IsMax> __attribute__((always_inline)) inline float hreduce8(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = IsMax ? _mm_max_ps(lo, hi) : _mm_min_ps(lo, hi);
    lo = IsMax ? _mm_max_ps(lo, _mm_movehl_ps(lo, lo)) : _mm_min_ps(lo, _mm_movehl_ps(lo, lo));
    __m128 s1 = _mm_shuffle_ps(lo, lo, 1);
    return _mm_cvtss_f32(IsMax ? _mm_max_ss(lo, s1) : _mm_min_ss(lo, s1));
}

__attribute__((always_inline)) inline void applyHardSwish(float *dst, const float *src, int n) {
    const __m256 c3 = _mm256_set1_ps(3.0f);
    const __m256 c1 = _mm256_set1_ps(1.0f);
    const __m256 inv6 = _mm256_set1_ps(1.0f / 6.0f);
    const __m256 zero = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 x = _mm256_loadu_ps(src + i);
        __m256 h = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_add_ps(x, c3), inv6), zero), c1);
        _mm256_storeu_ps(dst + i, _mm256_mul_ps(x, h));
    }
    for (; i < n; ++i) dst[i] = hardSwish(src[i]);
}

__attribute__((always_inline)) inline void quantizeS16(const float *x, int n,
                                                       int16_t *dst, float &scale) {
    const int nPad = (n + 7) & ~7;
    const __m256 signMask = _mm256_set1_ps(-0.0f);
    __m256 vMax = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8)
        vMax = _mm256_max_ps(vMax, _mm256_andnot_ps(signMask, _mm256_loadu_ps(x + i)));
    float peak = hreduce8<true>(vMax);
    for (; i < n; ++i) peak = std::max(peak, std::fabs(x[i]));
    scale = peak * (1.0f / 32767.0f);
    float inv = peak > 0.0f ? (32767.0f / peak) : 0.0f;
    const __m256 vInv = _mm256_set1_ps(inv);
    i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256i q0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + i), vInv));
        __m256i q1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + i + 8), vInv));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + i),
                            _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0xD8));
    }
    for (; i < n; ++i) {
        int q = static_cast<int>(std::nearbyintf(x[i] * inv));
        dst[i] = static_cast<int16_t>(std::clamp(q, -32767, 32767));
    }
    for (; i < nPad; ++i) dst[i] = 0;
}

// Quantizes float vector x[0..n) into safe uint8 [0, 127] (mathematically overflow-proof for maddubs!).
__attribute__((always_inline)) inline void quantizeU8Safe(const float *x, int n,
                                                          uint8_t *dst, float &scale,
                                                          float &minVal) {
    const int nPad = (n + 15) & ~15;
    __m256 vMin = _mm256_set1_ps(1e30f);
    __m256 vMax = _mm256_set1_ps(-1e30f);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 a = _mm256_loadu_ps(x + i);
        vMin = _mm256_min_ps(vMin, a);
        vMax = _mm256_max_ps(vMax, a);
    }
    float lo = hreduce8<false>(vMin);
    float hi = hreduce8<true>(vMax);
    for (; i < n; ++i) {
        if (x[i] < lo) lo = x[i];
        if (x[i] > hi) hi = x[i];
    }
    float span = hi - lo;
    minVal = lo;
    scale = span * (1.0f / 127.0f);
    float inv = span > 0.0f ? (127.0f / span) : 0.0f;
    const __m256 vLo = _mm256_set1_ps(lo);
    const __m256 vInv = _mm256_set1_ps(inv);
    const __m128i z128 = _mm_setzero_si128();
    i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256i q0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(x + i), vLo), vInv));
        __m256i q1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(x + i + 8), vLo), vInv));
        __m256i p16 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0xD8);
        __m128i p8 = _mm_packs_epi16(_mm256_castsi256_si128(p16), _mm256_extracti128_si256(p16, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + i), _mm_max_epi8(p8, z128));
    }
    for (; i < n; ++i) {
        int q = static_cast<int>(std::nearbyintf((x[i] - lo) * inv));
        dst[i] = static_cast<uint8_t>(std::clamp(q, 0, 127));
    }
    for (; i < nPad; ++i) dst[i] = 0;
}

inline float f16ToF32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &bits, 4);
    return out;
}

struct QLayerS16 {
    int inF = 0, outF = 0, inPad = 0, outPad = 0;
    std::vector<int16_t> wPack;
    std::vector<float> wScale;
    std::vector<float> bias;

    void init(int inDim, int outDim, const int8_t *wRowMajor, const float *scales,
              const float *biases) {
        inF = inDim;
        outF = outDim;
        inPad = (inDim + 7) & ~7;
        outPad = (outDim + 7) & ~7;
        wPack.assign(static_cast<size_t>(outPad) * inPad, 0);
        wScale.assign(outPad, 0.0f);
        bias.assign(outPad, 0.0f);
        for (int o = 0; o < outDim; ++o) {
            wScale[o] = scales[o];
            bias[o] = biases[o];
            int ob = o >> 3, lane = o & 7;
            for (int i = 0; i < inDim; ++i) {
                int ib = i >> 1, sub = i & 1;
                size_t idx = (static_cast<size_t>(ob) * (inPad >> 1) + ib) * 16 + lane * 2 + sub;
                wPack[idx] = static_cast<int16_t>(wRowMajor[static_cast<size_t>(o) * inDim + i]);
            }
        }
    }

    __attribute__((always_inline)) inline void run(const int16_t *qIn, float inScale,
                                                   float *out) const {
        const __m256 vInScale = _mm256_set1_ps(inScale);
        const int blocks = outPad >> 3;
        const int iPairs = inPad >> 1;
        for (int b = 0; b < blocks; ++b) {
            __m256i acc = _mm256_setzero_si256();
            const int16_t *pW = wPack.data() + static_cast<size_t>(b) * iPairs * 16;
            for (int ip = 0; ip < iPairs; ip += 4) {
                __m256i s0 = broadcastU32(qIn + ip * 2);
                __m256i s1 = broadcastU32(qIn + ip * 2 + 2);
                __m256i s2 = broadcastU32(qIn + ip * 2 + 4);
                __m256i s3 = broadcastU32(qIn + ip * 2 + 6);
                __m256i m01 = _mm256_add_epi32(
                    _mm256_madd_epi16(s0, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(pW))),
                    _mm256_madd_epi16(s1, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(pW + 16))));
                __m256i m23 = _mm256_add_epi32(
                    _mm256_madd_epi16(s2, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(pW + 32))),
                    _mm256_madd_epi16(s3, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(pW + 48))));
                acc = _mm256_add_epi32(acc, _mm256_add_epi32(m01, m23));
                pW += 64;
            }
            int o = b * 8;
            __m256 v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc),
                                       _mm256_mul_ps(_mm256_loadu_ps(wScale.data() + o), vInScale),
                                       _mm256_loadu_ps(bias.data() + o));
            _mm256_storeu_ps(out + o, v);
        }
    }
};

struct QLayerU8 {
    int inF = 0, outF = 0, inPad = 0, outPad = 0;
    std::vector<int8_t> wPack;
    std::vector<float> wScale;
    std::vector<float> bias;
    std::vector<float> rowSumScale;

    void init(int inDim, int outDim, const int8_t *wRowMajor, const float *scales,
              const float *biases) {
        inF = inDim;
        outF = outDim;
        inPad = (inDim + 15) & ~15;
        outPad = (outDim + 7) & ~7;
        wPack.assign(static_cast<size_t>(outPad) * inPad, 0);
        wScale.assign(outPad, 0.0f);
        bias.assign(outPad, 0.0f);
        rowSumScale.assign(outPad, 0.0f);
        for (int o = 0; o < outDim; ++o) {
            wScale[o] = scales[o];
            bias[o] = biases[o];
            int ob = o >> 3, lane = o & 7;
            int32_t rsum = 0;
            for (int i = 0; i < inDim; ++i) {
                int8_t q = wRowMajor[static_cast<size_t>(o) * inDim + i];
                rsum += static_cast<int32_t>(q);
                int ib = i >> 2, sub = i & 3;
                size_t idx = (static_cast<size_t>(ob) * (inPad >> 2) + ib) * 32 + lane * 4 + sub;
                wPack[idx] = q;
            }
            rowSumScale[o] = static_cast<float>(rsum) * scales[o];
        }
    }

    template <int NB>
    __attribute__((always_inline)) inline void runBlocks(const uint8_t *qIn, float inScale,
                                                         float minVal, int bStart,
                                                         float *out) const {
        const __m256 vInScale = _mm256_set1_ps(inScale);
        const __m256 vMin = _mm256_set1_ps(minVal);
        const __m256i ones = _mm256_set1_epi16(1);
        const int iQuads = inPad >> 2;
        const size_t blockStride = static_cast<size_t>(iQuads) * 32;
        __m256i acc[NB];
        const int8_t *pW[NB];
        for (int k = 0; k < NB; ++k) {
            acc[k] = _mm256_setzero_si256();
            pW[k] = wPack.data() + static_cast<size_t>(bStart + k) * blockStride;
        }
        for (int iq = 0; iq < iQuads; iq += 4) {
            __m256i u0 = broadcastU32(qIn + iq * 4);
            __m256i u1 = broadcastU32(qIn + iq * 4 + 4);
            __m256i u2 = broadcastU32(qIn + iq * 4 + 8);
            __m256i u3 = broadcastU32(qIn + iq * 4 + 12);
            for (int k = 0; k < NB; ++k) {
                const int8_t *w = pW[k];
                __m256i s0 = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(u0, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w))),
                    ones);
                __m256i s1 = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(u1, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w + 32))),
                    ones);
                __m256i s2 = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(u2, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w + 64))),
                    ones);
                __m256i s3 = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(u3, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w + 96))),
                    ones);
                acc[k] = _mm256_add_epi32(acc[k], _mm256_add_epi32(_mm256_add_epi32(s0, s1),
                                                                   _mm256_add_epi32(s2, s3)));
                pW[k] += 128;
            }
        }
        for (int k = 0; k < NB; ++k) {
            int o = (bStart + k) * 8;
            __m256 bAdj = _mm256_fmadd_ps(_mm256_loadu_ps(rowSumScale.data() + o), vMin,
                                          _mm256_loadu_ps(bias.data() + o));
            __m256 v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc[k]),
                                       _mm256_mul_ps(_mm256_loadu_ps(wScale.data() + o), vInScale),
                                       bAdj);
            _mm256_storeu_ps(out + o, v);
        }
    }

    __attribute__((always_inline)) inline void run(const uint8_t *qIn, float inScale, float minVal,
                                                   float *out) const {
        const int blocks = outPad >> 3;
        int b = 0;
        for (; b + 4 <= blocks; b += 4) runBlocks<4>(qIn, inScale, minVal, b, out);
        for (; b + 2 <= blocks; b += 2) runBlocks<2>(qIn, inScale, minVal, b, out);
        for (; b < blocks; ++b) runBlocks<1>(qIn, inScale, minVal, b, out);
    }
};

} // namespace pgv2q

struct PodGraphV2Avx2Backend final : public IModel {
    PodGraphV2Config cfg;

    pgv2q::QLayerS16 linPod;
    pgv2q::QLayerS16 linPair;
    std::vector<pgv2q::QLayerU8> linMate;
    std::vector<pgv2q::QLayerU8> linOpp;
    pgv2q::QLayerU8 linTeam;

    pgv2q::QLayerU8 linVal;
    std::vector<float> valW, valD;
    float valBiasW = 0.0f, valBiasD = 0.0f, valProgSkip = 0.0f;

    pgv2q::QLayerU8 linIntent;
    pgv2q::QLayerU8 linPlan1;
    pgv2q::QLayerU8 linPlan2;
    pgv2q::QLayerU8 linPol1;
    pgv2q::QLayerU8 linPol2;

    pgv2q::QLayerU8 linQuery;
    pgv2q::QLayerS16 linAct1;
    pgv2q::QLayerU8 linAct2;
    pgv2q::QLayerU8 linSyn;

    bool loaded = false;

    // Load `.pgv2q` quantized payload from memory buffer:
    //   magic "PGQ2" (4B), header int32[8] {ver=1, H, R, L, valH, polH, intentD, planH} (32B)
    //   each quantized layer: int8 w[out*in], uint16_t fp16 scale[out], uint16_t fp16 bias[out]
    //   value readout: float32 valW[valH], float32 valD[valH], float32 scalars[3]
    bool loadFromBuffer(const uint8_t *buf, size_t len) {
        size_t pos = 0;
        auto need = [&](size_t n) { return pos + n <= len; };
        if (!need(36) || std::memcmp(buf, "PGQ2", 4) != 0) return false;
        pos += 4;
        int32_t hdr[8] = {};
        std::memcpy(hdr, buf + pos, 32);
        pos += 32;
        if (hdr[0] != 1) return false;

        cfg.H = hdr[1];
        cfg.R = hdr[2];
        cfg.L = hdr[3];
        cfg.valHidden = hdr[4];
        cfg.polHidden = hdr[5];
        cfg.intentDim = hdr[6];
        cfg.planHidden = hdr[7];
        if (cfg.H > 96 || cfg.R > 32 || cfg.L < 1 || cfg.L > 4 || cfg.valHidden > 64 ||
            cfg.polHidden > 96 || cfg.intentDim > 32 || cfg.planHidden > 32) {
            return false;
        }

        auto readQ = [&](auto &layer, int inD, int outD) -> bool {
            size_t wBytes = static_cast<size_t>(outD) * inD;
            size_t sBytes = static_cast<size_t>(outD) * 2;
            if (!need(wBytes + 2 * sBytes)) return false;
            const int8_t *wPtr = reinterpret_cast<const int8_t *>(buf + pos);
            pos += wBytes;
            std::vector<float> sc(outD), bi(outD);
            for (int o = 0; o < outD; ++o) {
                uint16_t h;
                std::memcpy(&h, buf + pos, 2);
                pos += 2;
                sc[o] = pgv2q::f16ToF32(h);
            }
            for (int o = 0; o < outD; ++o) {
                uint16_t h;
                std::memcpy(&h, buf + pos, 2);
                pos += 2;
                bi[o] = pgv2q::f16ToF32(h);
            }
            layer.init(inD, outD, wPtr, sc.data(), bi.data());
            return true;
        };

        auto readF32Vec = [&](std::vector<float> &v, int n) -> bool {
            if (!need(static_cast<size_t>(n) * 4)) return false;
            v.resize(n);
            std::memcpy(v.data(), buf + pos, static_cast<size_t>(n) * 4);
            pos += static_cast<size_t>(n) * 4;
            return true;
        };

        const int H = cfg.H, R = cfg.R, L = cfg.L, I = cfg.intentDim;
        linMate.resize(L);
        linOpp.resize(L);
        bool ok = readQ(linPod, V2_POD_DIM, H) && readQ(linPair, V2_PAIR_DIM, R);
        for (int l = 0; l < L && ok; ++l)
            ok = readQ(linMate[l], H + R, H) && readQ(linOpp[l], H + R, H);
        ok = ok && readQ(linTeam, 4 * H, H) && readQ(linVal, 2 * H, cfg.valHidden);
        ok = ok && readF32Vec(valW, cfg.valHidden) && readF32Vec(valD, cfg.valHidden);
        if (!ok || !need(12)) return false;
        float sc3[3] = {};
        std::memcpy(sc3, buf + pos, 12);
        pos += 12;
        valBiasW = sc3[0];
        valBiasD = sc3[1];
        valProgSkip = sc3[2];

        ok = readQ(linIntent, H, I) && readQ(linPlan1, H + I, cfg.planHidden) &&
             readQ(linPlan2, cfg.planHidden, V2_PLAN_DIM) &&
             readQ(linPol1, 3 * H + I + 2 * V2_PLAN_DIM, cfg.polHidden) &&
             readQ(linPol2, cfg.polHidden, 50) &&
             readQ(linQuery, H + I + 2 * V2_PLAN_DIM, V2_QUERY_DIM) &&
             readQ(linAct1, V2_ACT_FEAT_DIM, V2_QUERY_DIM) &&
             readQ(linAct2, V2_QUERY_DIM, V2_QUERY_DIM) &&
             readQ(linSyn, V2_QUERY_DIM, V2_QUERY_DIM);
        loaded = ok;
        return ok;
    }

    bool loadBinary(const char *path) {
        std::FILE *fp = std::fopen(path, "rb");
        if (!fp) return false;
        std::fseek(fp, 0, SEEK_END);
        long sz = std::ftell(fp);
        std::fseek(fp, 0, SEEK_SET);
        if (sz <= 0) {
            std::fclose(fp);
            return false;
        }
        std::vector<uint8_t> buf(static_cast<size_t>(sz));
        bool rd = (std::fread(buf.data(), 1, buf.size(), fp) == buf.size());
        std::fclose(fp);
        return rd && loadFromBuffer(buf.data(), buf.size());
    }

    // Quantize directly from an in-memory FP32 PodGraphV2Backend (useful for tests/calibration).
    void loadFromFloatBackend(const PodGraphV2Backend &fp) {
        cfg = fp.cfg;
        auto conv = [](auto &dst, const LinearF32 &src) {
            std::vector<int8_t> wq(static_cast<size_t>(src.outDim) * src.inDim);
            std::vector<float> sc(src.outDim);
            for (int o = 0; o < src.outDim; ++o) {
                const float *row = &src.w[static_cast<size_t>(o) * src.inDim];
                float mx = 0.0f;
                for (int i = 0; i < src.inDim; ++i) mx = std::max(mx, std::fabs(row[i]));
                sc[o] = mx / 127.0f;
                float inv = mx > 0.0f ? (127.0f / mx) : 0.0f;
                for (int i = 0; i < src.inDim; ++i) {
                    int q = static_cast<int>(std::nearbyintf(row[i] * inv));
                    wq[static_cast<size_t>(o) * src.inDim + i] =
                        static_cast<int8_t>(std::clamp(q, -127, 127));
                }
            }
            dst.init(src.inDim, src.outDim, wq.data(), sc.data(), src.b.data());
        };
        conv(linPod, fp.linPod);
        conv(linPair, fp.linPair);
        linMate.resize(cfg.L);
        linOpp.resize(cfg.L);
        for (int l = 0; l < cfg.L; ++l) {
            conv(linMate[l], fp.linMate[l]);
            conv(linOpp[l], fp.linOpp[l]);
        }
        conv(linTeam, fp.linTeam);
        conv(linVal, fp.linVal);
        valW = fp.valW;
        valD = fp.valD;
        valBiasW = fp.valBiasW;
        valBiasD = fp.valBiasD;
        valProgSkip = fp.valProgSkip;
        conv(linIntent, fp.linIntent);
        conv(linPlan1, fp.linPlan1);
        conv(linPlan2, fp.linPlan2);
        conv(linPol1, fp.linPol1);
        conv(linPol2, fp.linPol2);
        conv(linQuery, fp.linQuery);
        conv(linAct1, fp.linAct1);
        conv(linAct2, fp.linAct2);
        conv(linSyn, fp.linSyn);
        loaded = true;
    }

    void runBackbone(const float xPod[4][V2_POD_DIM], const float xPair[V2_NUM_PAIRS][V2_PAIR_DIM],
                     float hOut[4][96], float eTeam[2][96]) const {
        const int H = cfg.H, R = cfg.R, L = cfg.L;
        alignas(32) float h[4][96] = {};
        alignas(32) float e[V2_NUM_PAIRS][32] = {};
        alignas(32) float eGate[V2_NUM_PAIRS][32] = {};
        alignas(32) int16_t q16[64];

        for (int i = 0; i < 4; ++i) {
            float sc = 0.0f;
            pgv2q::quantizeS16(xPod[i], V2_POD_DIM, q16, sc);
            linPod.run(q16, sc, h[i]);
            pgv2q::applyHardSwish(h[i], h[i], H);
        }
        for (int p = 0; p < V2_NUM_PAIRS; ++p) {
            float sc = 0.0f;
            pgv2q::quantizeS16(xPair[p], V2_PAIR_DIM, q16, sc);
            linPair.run(q16, sc, e[p]);
            pgv2q::applyHardSwish(e[p], e[p], R);
            for (int k = 0; k < R; ++k) eGate[p][k] = hardSigmoid(e[p][k]);
        }

        alignas(32) float msg[V2_NUM_PAIRS][128] = {};
        alignas(32) float aBuf[96] = {}, bBuf[96] = {}, oppAgg[128] = {}, hNext[4][96] = {};
        alignas(32) uint8_t q8[384];
        const int hr = H + R;

        const __m256 c3 = _mm256_set1_ps(3.0f);
        const __m256 c1 = _mm256_set1_ps(1.0f);
        const __m256 inv6 = _mm256_set1_ps(1.0f / 6.0f);
        const __m256 zero = _mm256_setzero_ps();
        const __m256 c025 = _mm256_set1_ps(0.25f);
        const __m256 c050 = _mm256_set1_ps(0.50f);
        const __m256 signMask = _mm256_set1_ps(-0.0f);

        for (int l = 0; l < L; ++l) {
            for (int p = 0; p < V2_NUM_PAIRS; ++p) {
                int dst = kPairDst[p];
                for (int k = 0; k < H; k += 8) {
                    __m256 hv = _mm256_load_ps(h[dst] + k);
                    __m256 gv = _mm256_load_ps(eGate[p] + (k & (R - 1)));
                    _mm256_store_ps(msg[p] + k, _mm256_mul_ps(hv, gv));
                }
                std::memcpy(&msg[p][H], e[p], sizeof(float) * R);
            }
            for (int i = 0; i < 4; ++i) {
                float sc = 0.0f, mn = 0.0f;
                pgv2q::quantizeU8Safe(msg[kMateEdgeIdx[i]], hr, q8, sc, mn);
                linMate[l].run(q8, sc, mn, aBuf);

                int e0 = kOppEdgeIdx[i][0], e1 = kOppEdgeIdx[i][1];
                for (int k = 0; k < hr; k += 8) {
                    __m256 m0 = _mm256_load_ps(msg[e0] + k);
                    __m256 m1 = _mm256_load_ps(msg[e1] + k);
                    __m256 agg = _mm256_fmadd_ps(c025, _mm256_add_ps(m0, m1),
                                                 _mm256_mul_ps(c050, _mm256_max_ps(m0, m1)));
                    _mm256_store_ps(oppAgg + k, agg);
                }
                pgv2q::quantizeU8Safe(oppAgg, hr, q8, sc, mn);
                linOpp[l].run(q8, sc, mn, bBuf);

                for (int k = 0; k < H; k += 8) {
                    __m256 av = _mm256_load_ps(aBuf + k);
                    __m256 bv = _mm256_load_ps(bBuf + k);
                    __m256 d = _mm256_sub_ps(av, bv);
                    __m256 g = _mm256_min_ps(
                        _mm256_max_ps(_mm256_mul_ps(_mm256_add_ps(d, c3), inv6), zero), c1);
                    __m256 nxt = _mm256_fmadd_ps(_mm256_add_ps(av, bv), g, _mm256_load_ps(h[i] + k));
                    _mm256_store_ps(hNext[i] + k, nxt);
                }
            }
            for (int i = 0; i < 4; ++i) std::memcpy(h[i], hNext[i], sizeof(float) * H);
        }

        alignas(32) float aTeam[2][192] = {};
        for (int t = 0; t < 2; ++t) {
            int p0 = 2 * t, p1 = 2 * t + 1;
            for (int k = 0; k < H; k += 8) {
                __m256 v0 = _mm256_load_ps(h[p0] + k);
                __m256 v1 = _mm256_load_ps(h[p1] + k);
                _mm256_store_ps(aTeam[t] + k, _mm256_add_ps(v0, v1));
                _mm256_store_ps(aTeam[t] + H + k, _mm256_andnot_ps(signMask, _mm256_sub_ps(v0, v1)));
            }
        }
        alignas(32) float catTU[384] = {}, catUT[384] = {};
        std::memcpy(catTU, aTeam[0], sizeof(float) * 2 * H);
        std::memcpy(catTU + 2 * H, aTeam[1], sizeof(float) * 2 * H);
        std::memcpy(catUT, aTeam[1], sizeof(float) * 2 * H);
        std::memcpy(catUT + 2 * H, aTeam[0], sizeof(float) * 2 * H);

        float sc = 0.0f, mn = 0.0f;
        pgv2q::quantizeU8Safe(catTU, 4 * H, q8, sc, mn);
        linTeam.run(q8, sc, mn, eTeam[0]);
        pgv2q::applyHardSwish(eTeam[0], eTeam[0], H);

        pgv2q::quantizeU8Safe(catUT, 4 * H, q8, sc, mn);
        linTeam.run(q8, sc, mn, eTeam[1]);
        pgv2q::applyHardSwish(eTeam[1], eTeam[1], H);

        for (int i = 0; i < 4; ++i) std::memcpy(hOut[i], h[i], sizeof(float) * H);
    }

    float evalValueFromTeams(const float eTeam[2][96], float progDiffTeam0) const {
        const int H = cfg.H;
        alignas(32) float cat01[192] = {}, cat10[192] = {};
        std::memcpy(cat01, eTeam[0], sizeof(float) * H);
        std::memcpy(cat01 + H, eTeam[1], sizeof(float) * H);
        std::memcpy(cat10, eTeam[1], sizeof(float) * H);
        std::memcpy(cat10 + H, eTeam[0], sizeof(float) * H);

        alignas(32) uint8_t q8[192];
        alignas(32) float u01[64] = {}, u10[64] = {};
        float sc = 0.0f, mn = 0.0f;
        pgv2q::quantizeU8Safe(cat01, 2 * H, q8, sc, mn);
        linVal.run(q8, sc, mn, u01);
        pgv2q::applyHardSwish(u01, u01, cfg.valHidden);

        pgv2q::quantizeU8Safe(cat10, 2 * H, q8, sc, mn);
        linVal.run(q8, sc, mn, u10);
        pgv2q::applyHardSwish(u10, u10, cfg.valHidden);

        float w = valBiasW + valProgSkip * progDiffTeam0;
        float l = valBiasW - valProgSkip * progDiffTeam0;
        float d = valBiasD;
        for (int k = 0; k < cfg.valHidden; ++k) {
            w += valW[k] * u01[k];
            l += valW[k] * u10[k];
            d += valD[k] * (u01[k] + u10[k]);
        }
        float m = std::max({w, l, d});
        float ew = std::exp(w - m), el = std::exp(l - m), ed = std::exp(d - m);
        return (ew - el) / ((ew + el) + ed);
    }

    void evalTeamPolicyBranch(const float h[4][96], const float eTeam[2][96], const float zTeam[32],
                              const float planLead[V2_PLAN_DIM], const float planSup[V2_PLAN_DIM],
                              int t, int leadPod, int supPod, float outLogits50[50]) const {
        const int H = cfg.H, I = cfg.intentDim;
        alignas(32) uint8_t q8[416];
        alignas(32) float polIn[416] = {}, polHid[96] = {}, polOut[56] = {};
        float sc = 0.0f, mn = 0.0f;
        int pos = 0;
        std::memcpy(polIn + pos, eTeam[t], sizeof(float) * H); pos += H;
        std::memcpy(polIn + pos, zTeam, sizeof(float) * I); pos += I;
        std::memcpy(polIn + pos, h[leadPod], sizeof(float) * H); pos += H;
        std::memcpy(polIn + pos, h[supPod], sizeof(float) * H); pos += H;
        std::memcpy(polIn + pos, planLead, sizeof(float) * V2_PLAN_DIM); pos += V2_PLAN_DIM;
        std::memcpy(polIn + pos, planSup, sizeof(float) * V2_PLAN_DIM); pos += V2_PLAN_DIM;
        pgv2q::quantizeU8Safe(polIn, pos, q8, sc, mn);
        linPol1.run(q8, sc, mn, polHid);
        pgv2q::applyHardSwish(polHid, polHid, cfg.polHidden);
        pgv2q::quantizeU8Safe(polHid, cfg.polHidden, q8, sc, mn);
        linPol2.run(q8, sc, mn, polOut);
        std::memcpy(outLogits50, polOut, sizeof(float) * 50);
    }

    void evalTeamIntentAndPlans(const float h[4][96], const float eTeam[2][96], int t,
                                float zTeam[32], float podPlan0[V2_PLAN_DIM],
                                float podPlan1[V2_PLAN_DIM]) const {
        const int H = cfg.H, I = cfg.intentDim;
        alignas(32) uint8_t q8[160];
        float sc = 0.0f, mn = 0.0f;
        pgv2q::quantizeU8Safe(eTeam[t], H, q8, sc, mn);
        linIntent.run(q8, sc, mn, zTeam);
        pgv2q::applyHardSwish(zTeam, zTeam, I);

        int a = 2 * t, b = 2 * t + 1;
        alignas(32) float planIn[128] = {}, planHid[32] = {};
        for (int idx = 0; idx < 2; ++idx) {
            int p = idx == 0 ? a : b;
            std::memcpy(planIn, h[p], sizeof(float) * H);
            std::memcpy(planIn + H, zTeam, sizeof(float) * I);
            pgv2q::quantizeU8Safe(planIn, H + I, q8, sc, mn);
            linPlan1.run(q8, sc, mn, planHid);
            pgv2q::applyHardSwish(planHid, planHid, cfg.planHidden);
            pgv2q::quantizeU8Safe(planHid, cfg.planHidden, q8, sc, mn);
            linPlan2.run(q8, sc, mn, idx == 0 ? podPlan0 : podPlan1);
        }
    }

    void evalTeamPlanAndPolicy(const float h[4][96], const float eTeam[2][96], int t,
                               float podPlanA[V2_PLAN_DIM], float podPlanB[V2_PLAN_DIM],
                               float outLogits50[50], float *outZTeam = nullptr) const {
        alignas(32) float zTeam[32] = {};
        evalTeamIntentAndPlans(h, eTeam, t, zTeam, podPlanA, podPlanB);
        if (outZTeam) std::memcpy(outZTeam, zTeam, sizeof(float) * cfg.intentDim);
        evalTeamPolicyBranch(h, eTeam, zTeam, podPlanA, podPlanB, t, 2 * t, 2 * t + 1, outLogits50);
    }

    float evalValue(const Track &tr, const GameState &g, const TeamCommitment &commit,
                    const SoloReach &solo) const override {
        if (g.terminal) return g.winner == RESULT_DRAW ? 0.0f : (g.winner == 0 ? 1.0f : -1.0f);
        float xPod[4][V2_POD_DIM], xPair[V2_NUM_PAIRS][V2_PAIR_DIM];
        extractFeaturesV2(tr, g, commit, solo, xPod, xPair);
        alignas(32) float h[4][96], eTeam[2][96];
        runBackbone(xPod, xPair, h, eTeam);
        float v = evalValueFromTeams(eTeam, xPod[0][49]);
        applyTimeoutShaping(tr, g, v);
        return static_cast<float>(clampD(v, -1.0, 1.0));
    }

    // Role-aligned single-side policy (matches assignRoles ordering)
    bool evalSidePolicy(const Track &tr, const GameState &g, int side,
                        const TeamCommitment &commit, const SoloReach &solo,
                        float outLogits50[50]) const override {
        float xPod[4][V2_POD_DIM], xPair[V2_NUM_PAIRS][V2_PAIR_DIM];
        extractFeaturesV2(tr, g, commit, solo, xPod, xPair);
        alignas(32) float h[4][96], eTeam[2][96];
        runBackbone(xPod, xPair, h, eTeam);
        alignas(32) float zTeam[32] = {}, p0[V2_PLAN_DIM], p1[V2_PLAN_DIM];
        evalTeamIntentAndPlans(h, eTeam, side, zTeam, p0, p1);
        int ord[4];
        assignRoles(tr, g, side, ord);
        bool swapped = (ord[0] == 2 * side + 1);
        evalTeamPolicyBranch(h, eTeam, zTeam, swapped ? p1 : p0, swapped ? p0 : p1, side,
                             ord[0], ord[1], outLogits50);
        return true;
    }

    // Exact dual-branch role-equivariant policy matching training (evaluates both (2s, 2s+1) and (2s+1, 2s))!
    bool evalSidePolicyDual(const Track &tr, const GameState &g, int side,
                            const TeamCommitment &commit, const SoloReach &solo,
                            float outLogits01[50], float outLogits10[50]) const override {
        float xPod[4][V2_POD_DIM], xPair[V2_NUM_PAIRS][V2_PAIR_DIM];
        extractFeaturesV2(tr, g, commit, solo, xPod, xPair);
        alignas(32) float h[4][96], eTeam[2][96];
        runBackbone(xPod, xPair, h, eTeam);
        alignas(32) float zTeam[32] = {}, p0[V2_PLAN_DIM], p1[V2_PLAN_DIM];
        evalTeamIntentAndPlans(h, eTeam, side, zTeam, p0, p1);
        int a = 2 * side, b = 2 * side + 1;
        evalTeamPolicyBranch(h, eTeam, zTeam, p0, p1, side, a, b, outLogits01);
        evalTeamPolicyBranch(h, eTeam, zTeam, p1, p0, side, b, a, outLogits10);
        return true;
    }

    void evalFull(const Track &tr, const GameState &g, const TeamCommitment &commit,
                  const SoloReach &solo, ModelEval &out) const override {
        out = {};
        float xPod[4][V2_POD_DIM], xPair[V2_NUM_PAIRS][V2_PAIR_DIM];
        extractFeaturesV2(tr, g, commit, solo, xPod, xPair);
        alignas(32) float h[4][96], eTeam[2][96];
        runBackbone(xPod, xPair, h, eTeam);
        float v0 = g.terminal
                       ? (g.winner == RESULT_DRAW ? 0.0f : (g.winner == 0 ? 1.0f : -1.0f))
                       : evalValueFromTeams(eTeam, xPod[0][49]);
        if (!g.terminal) applyTimeoutShaping(tr, g, v0);
        out.value[0] = static_cast<float>(clampD(v0, -1.0, 1.0));
        out.value[1] = -out.value[0];

        const int H = cfg.H, I = cfg.intentDim;
        alignas(32) uint8_t q8[192];
        alignas(32) float zTeam[2][32] = {};
        for (int t = 0; t < 2; ++t) {
            int a = 2 * t, b = 2 * t + 1;
            evalTeamPlanAndPolicy(h, eTeam, t, out.podPlan[a], out.podPlan[b],
                                  out.discreteLogits[t], zTeam[t]);
            alignas(32) float qIn[160] = {};
            for (int pIdx : {a, b}) {
                int mate = pIdx ^ 1;
                int qp = 0;
                std::memcpy(qIn + qp, h[pIdx], sizeof(float) * H); qp += H;
                std::memcpy(qIn + qp, zTeam[t], sizeof(float) * I); qp += I;
                std::memcpy(qIn + qp, out.podPlan[pIdx], sizeof(float) * V2_PLAN_DIM); qp += V2_PLAN_DIM;
                std::memcpy(qIn + qp, out.podPlan[mate], sizeof(float) * V2_PLAN_DIM); qp += V2_PLAN_DIM;
                float sc = 0.0f, mn = 0.0f;
                pgv2q::quantizeU8Safe(qIn, qp, q8, sc, mn);
                linQuery.run(q8, sc, mn, out.podQuery[pIdx]);
            }
        }
        out.hasDiscrete = true;
        out.hasPlan = true;
        out.hasScorer = true;
    }

    float scoreCandidate(const ModelEval &ev, int side, const ActionFeat &a0,
                         const ActionFeat &a1) const override {
        if (!ev.hasScorer) return 0.0f;
        alignas(32) int16_t q16[32];
        alignas(32) uint8_t q8[64];
        alignas(32) float h0[32], h1[32], k0[32], k1[32], wk1[32];
        float sc = 0.0f, mn = 0.0f;
        pgv2q::quantizeS16(a0.v, V2_ACT_FEAT_DIM, q16, sc);
        linAct1.run(q16, sc, h0);
        pgv2q::applyHardSwish(h0, h0, V2_QUERY_DIM);

        pgv2q::quantizeS16(a1.v, V2_ACT_FEAT_DIM, q16, sc);
        linAct1.run(q16, sc, h1);
        pgv2q::applyHardSwish(h1, h1, V2_QUERY_DIM);

        pgv2q::quantizeU8Safe(h0, V2_QUERY_DIM, q8, sc, mn);
        linAct2.run(q8, sc, mn, k0);

        pgv2q::quantizeU8Safe(h1, V2_QUERY_DIM, q8, sc, mn);
        linAct2.run(q8, sc, mn, k1);

        pgv2q::quantizeU8Safe(k1, V2_QUERY_DIM, q8, sc, mn);
        linSyn.run(q8, sc, mn, wk1);

        int p0 = 2 * side, p1 = 2 * side + 1;
        float sInd = 0.0f, sSyn = 0.0f;
        for (int i = 0; i < V2_QUERY_DIM; ++i) {
            sInd += ev.podQuery[p0][i] * k0[i] + ev.podQuery[p1][i] * k1[i];
            sSyn += k0[i] * wk1[i];
        }
        return sInd * (1.0f / 5.6568542f) + sSyn * (1.0f / 32.0f);
    }
};

} // namespace mpr
