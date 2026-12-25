#pragma once
// Zero-drift AVX2/FMA C++ inference engine for GPU-trained `PodGraphContinuous` (.pgc) weights.
// Shares exact feature extraction & continuous action decoding with `src/rl_gpu/mpr_env_core.cuh`.
// Supports multi-candidate continuous proposal generation (mean + apex-cut + full-speed + shield hybrid)
// from ONE single ~25 us forward pass!
#include "../core/contact.hpp"
#include "../core/physics.hpp"
#include "../rl_gpu/mpr_env_core.cuh"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace mpr {

struct ContinuousPolicyNet {
    static constexpr int kMaxNode = 128;
    static constexpr int kMaxEdge = 64;
    static constexpr int kMaxLayers = 4;

    int dNode = 0, dEdge = 0, nLayers = 0;
    bool loaded = false;
    std::map<std::string, std::vector<float>> w;

    struct LinRef {
        const float *W = nullptr;
        const float *b = nullptr;
    };
    struct NormRef {
        const float *g = nullptr;
        const float *b = nullptr;
    };
    struct BlockRef {
        LinRef msg0, msg2, upd0, upd2;
        NormRef norm;
    };

    LinRef podEnc0, podEnc3, pairEnc0, pairEnc2;
    NormRef podEnc1;
    BlockRef blk[kMaxLayers];
    LinRef actor0, actor2, angMu, thrMu, modeLogits, val0, val2;

    LinRef bindLin(const std::string &pref) const {
        return {w.at(pref + ".weight").data(), w.at(pref + ".bias").data()};
    }
    NormRef bindNorm(const std::string &pref) const {
        return {w.at(pref + ".weight").data(), w.at(pref + ".bias").data()};
    }

    bool loadPgc(const char *path) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) return false;
        char magic[4] = {};
        ifs.read(magic, 4);
        if (std::memcmp(magic, "PGC1", 4) != 0) return false;
        int32_t hdr[4] = {};
        ifs.read(reinterpret_cast<char *>(hdr), sizeof(hdr));
        dNode = hdr[0];
        dEdge = hdr[1];
        nLayers = hdr[2];
        int32_t nTensors = hdr[3];
        if (dNode <= 0 || dNode > kMaxNode || dEdge <= 0 || dEdge > kMaxEdge ||
            nLayers <= 0 || nLayers > kMaxLayers) {
            return false;
        }
        w.clear();
        for (int i = 0; i < nTensors; ++i) {
            uint32_t klen = 0, numel = 0;
            ifs.read(reinterpret_cast<char *>(&klen), 4);
            ifs.read(reinterpret_cast<char *>(&numel), 4);
            std::string key(klen, '\0');
            ifs.read(&key[0], klen);
            std::vector<float> buf(numel);
            ifs.read(reinterpret_cast<char *>(buf.data()), static_cast<std::streamsize>(numel * 4));
            w.emplace(std::move(key), std::move(buf));
        }
        if (!ifs.good()) return false;

        podEnc0 = bindLin("pod_enc.0");
        podEnc1 = bindNorm("pod_enc.1");
        podEnc3 = bindLin("pod_enc.3");
        pairEnc0 = bindLin("pair_enc.0");
        pairEnc2 = bindLin("pair_enc.2");
        for (int L = 0; L < nLayers; ++L) {
            std::string lp = "blocks." + std::to_string(L);
            blk[L].msg0 = bindLin(lp + ".msg_mlp.0");
            blk[L].msg2 = bindLin(lp + ".msg_mlp.2");
            blk[L].upd0 = bindLin(lp + ".upd_mlp.0");
            blk[L].upd2 = bindLin(lp + ".upd_mlp.2");
            blk[L].norm = bindNorm(lp + ".norm");
        }
        actor0 = bindLin("actor_trunk.0");
        actor2 = bindLin("actor_trunk.2");
        angMu = bindLin("ang_mu");
        thrMu = bindLin("thr_mu");
        modeLogits = bindLin("mode_logits");
        val0 = bindLin("val_net.0");
        val2 = bindLin("val_net.2");
        loaded = true;
        return true;
    }

    static inline float silu(float x) { return x / (1.0f + std::exp(-x)); }

    static inline float dotF32(const float *a, const float *b, int n) {
        int i = 0;
#if defined(__AVX2__)
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        for (; i + 16 <= n; i += 16) {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
        }
        acc0 = _mm256_add_ps(acc0, acc1);
        for (; i + 8 <= n; i += 8) {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        }
        __m128 lo = _mm256_castps256_ps128(acc0);
        __m128 hi = _mm256_extractf128_ps(acc0, 1);
        __m128 s = _mm_add_ps(lo, hi);
        s = _mm_hadd_ps(s, s);
        s = _mm_hadd_ps(s, s);
        float sum = _mm_cvtss_f32(s);
#else
        float sum = 0.0f;
#endif
        for (; i < n; ++i) sum += a[i] * b[i];
        return sum;
    }

    static inline void linearRef(const LinRef &r, const float *in, int inDim, float *out, int outDim) {
        for (int o = 0; o < outDim; ++o) {
            out[o] = r.b[o] + dotF32(r.W + o * inDim, in, inDim);
        }
    }

    static inline void layerNormRef(const NormRef &r, float *x, int dim) {
        float mean = 0.0f;
        for (int i = 0; i < dim; ++i) mean += x[i];
        mean /= static_cast<float>(dim);
        float var = 0.0f;
        for (int i = 0; i < dim; ++i) {
            float d = x[i] - mean;
            var += d * d;
        }
        float invStd = 1.0f / std::sqrt(var / static_cast<float>(dim) + 1e-5f);
        for (int i = 0; i < dim; ++i) x[i] = (x[i] - mean) * invStd * r.g[i] + r.b[i];
    }

    static void toGpuEnv(const Track &tr, const GameState &g, mpr_gpu::EnvState &e) {
        e = {};
        e.laps = tr.laps;
        e.numCp = tr.numCp;
        e.totalCp = tr.totalCp;
        for (int i = 0; i < tr.numCp; ++i) {
            e.cpX[i] = tr.cpX[i];
            e.cpY[i] = tr.cpY[i];
        }
        mpr_gpu::precomputeTrack(e);
        e.turn = g.turn;
        e.timeout[0] = g.timeout[0];
        e.timeout[1] = g.timeout[1];
        e.teamPassed[0] = g.teamPassed[0];
        e.teamPassed[1] = g.teamPassed[1];
        for (int k = 0; k < 4; ++k) {
            e.pods[k].x = g.pods[k].x;
            e.pods[k].y = g.pods[k].y;
            e.pods[k].vx = g.pods[k].vx;
            e.pods[k].vy = g.pods[k].vy;
            e.pods[k].angleDeg = g.pods[k].angleDeg;
            e.pods[k].angleRad = g.pods[k].angleRad;
            e.pods[k].nextCp = g.pods[k].nextCp;
            e.pods[k].passedCp = g.pods[k].passedCp;
            e.pods[k].shieldCd = g.pods[k].shieldCd;
            e.pods[k].shielded = g.pods[k].shielded ? 1 : 0;
            e.pods[k].boostAvail = g.pods[k].boostAvail ? 1 : 0;
        }
    }

    struct RawPodOut {
        float dAng;
        float thr;
        int bestMode;
        float modeLogits[3];
    };

    void forwardSide(const Track &tr, const GameState &g, int side,
                     mpr_gpu::EnvState &env, RawPodOut podOut[2], float *valOut = nullptr) const {
        toGpuEnv(tr, g, env);
        alignas(32) float xPod[4 * mpr_gpu::kPodFeatDim];
        alignas(32) float xPair[mpr_gpu::kNumPairs * mpr_gpu::kPairFeatDim];
        mpr_gpu::extractSideFeatures(env, side, xPod, xPair);

        alignas(32) float h[4 * kMaxNode];
        alignas(32) float hNext[4 * kMaxNode];
        alignas(32) float agg[4 * kMaxNode];
        alignas(32) float e[mpr_gpu::kNumPairs * kMaxEdge];
        alignas(32) float tmp[kMaxNode];
        alignas(32) float etmp[kMaxEdge];

        for (int i = 0; i < 4; ++i) {
            linearRef(podEnc0, xPod + i * mpr_gpu::kPodFeatDim, mpr_gpu::kPodFeatDim, tmp, dNode);
            layerNormRef(podEnc1, tmp, dNode);
            for (int k = 0; k < dNode; ++k) tmp[k] = silu(tmp[k]);
            linearRef(podEnc3, tmp, dNode, h + i * dNode, dNode);
        }
        for (int p = 0; p < mpr_gpu::kNumPairs; ++p) {
            linearRef(pairEnc0, xPair + p * mpr_gpu::kPairFeatDim, mpr_gpu::kPairFeatDim, etmp, dEdge);
            for (int k = 0; k < dEdge; ++k) etmp[k] = silu(etmp[k]);
            linearRef(pairEnc2, etmp, dEdge, e + p * dEdge, dEdge);
        }

        const int pA[6] = {0, 0, 0, 1, 1, 2};
        const int pB[6] = {1, 2, 3, 2, 3, 3};
        alignas(32) float msgIn[kMaxNode * 2 + kMaxEdge];
        alignas(32) float msgH[kMaxNode];
        alignas(32) float msgOut[kMaxNode];
        alignas(32) float updIn[kMaxNode * 2];

        for (int L = 0; L < nLayers; ++L) {
            std::memset(agg, 0, sizeof(float) * static_cast<size_t>(4 * dNode));
            for (int pe = 0; pe < 6; ++pe) {
                int ends[2][2] = {{pA[pe], pB[pe]}, {pB[pe], pA[pe]}};
                for (int dir = 0; dir < 2; ++dir) {
                    int dst = ends[dir][0], src = ends[dir][1];
                    std::memcpy(msgIn, h + dst * dNode, static_cast<size_t>(dNode * 4));
                    std::memcpy(msgIn + dNode, h + src * dNode, static_cast<size_t>(dNode * 4));
                    std::memcpy(msgIn + 2 * dNode, e + pe * dEdge, static_cast<size_t>(dEdge * 4));
                    linearRef(blk[L].msg0, msgIn, dNode * 2 + dEdge, msgH, dNode);
                    for (int k = 0; k < dNode; ++k) msgH[k] = silu(msgH[k]);
                    linearRef(blk[L].msg2, msgH, dNode, msgOut, dNode);
                    for (int k = 0; k < dNode; ++k) agg[dst * dNode + k] += msgOut[k] * (1.0f / 3.0f);
                }
            }
            for (int i = 0; i < 4; ++i) {
                std::memcpy(updIn, h + i * dNode, static_cast<size_t>(dNode * 4));
                std::memcpy(updIn + dNode, agg + i * dNode, static_cast<size_t>(dNode * 4));
                linearRef(blk[L].upd0, updIn, dNode * 2, msgH, dNode);
                for (int k = 0; k < dNode; ++k) msgH[k] = silu(msgH[k]);
                linearRef(blk[L].upd2, msgH, dNode, msgOut, dNode);
                for (int k = 0; k < dNode; ++k) hNext[i * dNode + k] = h[i * dNode + k] + msgOut[k];
                layerNormRef(blk[L].norm, hNext + i * dNode, dNode);
            }
            std::memcpy(h, hNext, static_cast<size_t>(4 * dNode * 4));
        }

        alignas(32) float ownMean[kMaxNode], ownMax[kMaxNode], oppMean[kMaxNode], oppMax[kMaxNode];
        for (int k = 0; k < dNode; ++k) {
            ownMean[k] = 0.5f * (h[k] + h[dNode + k]);
            ownMax[k] = std::max(h[k], h[dNode + k]);
            oppMean[k] = 0.5f * (h[2 * dNode + k] + h[3 * dNode + k]);
            oppMax[k] = std::max(h[2 * dNode + k], h[3 * dNode + k]);
        }

        if (valOut) {
            alignas(32) float vin[4 * kMaxNode], vh[kMaxNode];
            float fFwd = 0.0f, fRev = 0.0f;
            std::memcpy(vin, ownMean, static_cast<size_t>(dNode * 4));
            std::memcpy(vin + dNode, ownMax, static_cast<size_t>(dNode * 4));
            std::memcpy(vin + 2 * dNode, oppMean, static_cast<size_t>(dNode * 4));
            std::memcpy(vin + 3 * dNode, oppMax, static_cast<size_t>(dNode * 4));
            linearRef(val0, vin, 4 * dNode, vh, dNode);
            for (int k = 0; k < dNode; ++k) vh[k] = silu(vh[k]);
            linearRef(val2, vh, dNode, &fFwd, 1);

            std::memcpy(vin, oppMean, static_cast<size_t>(dNode * 4));
            std::memcpy(vin + dNode, oppMax, static_cast<size_t>(dNode * 4));
            std::memcpy(vin + 2 * dNode, ownMean, static_cast<size_t>(dNode * 4));
            std::memcpy(vin + 3 * dNode, ownMax, static_cast<size_t>(dNode * 4));
            linearRef(val0, vin, 4 * dNode, vh, dNode);
            for (int k = 0; k < dNode; ++k) vh[k] = silu(vh[k]);
            linearRef(val2, vh, dNode, &fRev, 1);
            *valOut = std::tanh(0.5f * (fFwd - fRev));
        }

        alignas(32) float ain[4 * kMaxNode], ah1[kMaxNode], ah2[kMaxNode];
        for (int k = 0; k < 2; ++k) {
            int mate = 1 - k;
            std::memcpy(ain, h + k * dNode, static_cast<size_t>(dNode * 4));
            std::memcpy(ain + dNode, h + mate * dNode, static_cast<size_t>(dNode * 4));
            std::memcpy(ain + 2 * dNode, ownMean, static_cast<size_t>(dNode * 4));
            std::memcpy(ain + 3 * dNode, oppMean, static_cast<size_t>(dNode * 4));
            linearRef(actor0, ain, 4 * dNode, ah1, dNode);
            for (int i = 0; i < dNode; ++i) ah1[i] = silu(ah1[i]);
            linearRef(actor2, ah1, dNode, ah2, dNode);
            for (int i = 0; i < dNode; ++i) ah2[i] = silu(ah2[i]);

            float muA = 0.0f, muT = 0.0f, ml[3] = {};
            linearRef(angMu, ah2, dNode, &muA, 1);
            linearRef(thrMu, ah2, dNode, &muT, 1);
            linearRef(modeLogits, ah2, dNode, ml, 3);
            int globalPod = 2 * side + k;
            if (!g.pods[globalPod].boostAvail || g.pods[globalPod].shieldCd > 0) ml[1] = -1e9f;
            int bestMode = 0;
            if (ml[1] > ml[bestMode]) bestMode = 1;
            if (ml[2] > ml[bestMode]) bestMode = 2;

            podOut[k].dAng = std::tanh(muA * 2.5f);
            podOut[k].thr = 0.5f * (1.0f + std::tanh(muT * 2.5f));
            podOut[k].bestMode = bestMode;
            podOut[k].modeLogits[0] = ml[0];
            podOut[k].modeLogits[1] = ml[1];
            podOut[k].modeLogits[2] = ml[2];
        }
    }

    static JointMove buildMove(const mpr_gpu::EnvState &env, int side,
                               const float dAng[2], const float thr[2], const int mode[2]) {
        JointMove jm{};
        for (int k = 0; k < 2; ++k) {
            double tx = 0.0, ty = 0.0;
            int tOut = 0;
            mpr_gpu::decodeContinuousCmd(env, 2 * side + k, dAng[k], thr[k], mode[k], tx, ty, tOut);
            jm.move[k] = {tx, ty, tOut};
        }
        return jm;
    }

    JointMove decide(const Track &tr, const GameState &g, int side = 0, float *valOut = nullptr) const {
        mpr_gpu::EnvState env{};
        RawPodOut po[2];
        forwardSide(tr, g, side, env, po, valOut);
        float da[2] = {po[0].dAng, po[1].dAng};
        float th[2] = {po[0].thr, po[1].thr};
        int md[2] = {po[0].bestMode, po[1].bestMode};
        return buildMove(env, side, da, th, md);
    }

    // Generate up to `maxCand` diverse continuous joint moves from ONE single forward pass!
    int decideCandidates(const Track &tr, const GameState &g, int side,
                         JointMove outMoves[4], double outFees[4], int maxCand = 4) const {
        mpr_gpu::EnvState env{};
        RawPodOut po[2];
        forwardSide(tr, g, side, env, po, nullptr);
        int n = 0;
        auto push = [&](const float da[2], const float th[2], const int md[2], double fee) {
            if (n >= maxCand) return;
            JointMove jm = buildMove(env, side, da, th, md);
            for (int i = 0; i < n; ++i)
                if (outMoves[i] == jm) return;
            outMoves[n] = jm;
            outFees[n] = fee;
            ++n;
        };

        // 1. Exact continuous deterministic mean
        float da0[2] = {po[0].dAng, po[1].dAng};
        float th0[2] = {po[0].thr, po[1].thr};
        int md0[2] = {po[0].bestMode, po[1].bestMode};
        push(da0, th0, md0, 0.0);

        if (maxCand > 1) {
            // 2. Sharper continuous apex-cut variant
            float da1[2] = {std::clamp(po[0].dAng * 1.35f, -1.0f, 1.0f),
                            std::clamp(po[1].dAng * 1.35f, -1.0f, 1.0f)};
            float th1[2] = {po[0].thr * 0.85f, po[1].thr * 0.85f};
            push(da1, th1, md0, 0.14);

            // 3. Full-throttle / boost continuous sprint variant
            float th2[2] = {1.0f, 1.0f};
            int md2[2] = {md0[0], md0[1]};
            for (int k = 0; k < 2; ++k) {
                if (md2[k] == 0 && po[k].modeLogits[1] > po[k].modeLogits[0] - 1.2f) md2[k] = 1;
            }
            push(da0, th2, md2, 0.14);

            // 4. Danger-aware continuous + SHIELD hybrid (for collision/escort clashes)
            bool danger[4];
            computeShieldDanger(g, danger);
            int md3[2] = {md0[0], md0[1]};
            bool changed = false;
            for (int k = 0; k < 2; ++k) {
                if (danger[2 * side + k] && md3[k] != 2) {
                    md3[k] = 2;
                    changed = true;
                }
            }
            if (changed) push(da0, th0, md3, 0.18);
        }
        return n;
    }
};

} // namespace mpr
