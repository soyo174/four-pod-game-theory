#pragma once
// Zero-drift AVX2/FMA C++ inference engine for v3 Plan-Conditioned Continuous RL (`.pgc3`).
// Shares exact danger-masked SHIELD, cross-turn persistent commitment `prevPlan`, and
// two-stage `Plan_A/Plan_B -> Plan-Conditioned Continuous Actor` with `train_ppo_v3.py`.
#include "../core/physics.hpp"
#include "../rl_gpu/mpr_env_core_v3.cuh"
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

struct ContinuousPolicyV3State {
    float prevPlan[2][mpr_gpu_v3::kPlanDim] = {};
    float streak = 0.0f;
    void reset() {
        std::memset(prevPlan, 0, sizeof(prevPlan));
        streak = 0.0f;
    }
};

struct ContinuousPolicyV3Net {
    static constexpr int kMaxNode = 128;
    static constexpr int kMaxEdge = 64;
    static constexpr int kMaxLayers = 4;
    static constexpr int kPlanDim = mpr_gpu_v3::kPlanDim;

    int dNode = 0, dEdge = 0, nLayers = 0;
    bool loaded = false;
    std::map<std::string, std::vector<float>> w;

    struct LinRef { const float *W = nullptr; const float *b = nullptr; };
    struct NormRef { const float *g = nullptr; const float *b = nullptr; };
    struct BlockRef { LinRef msg0, msg2, upd0, upd2; NormRef norm; };

    LinRef podEnc0, podEnc3, pairEnc0, pairEnc2;
    NormRef podEnc1;
    BlockRef blk[kMaxLayers];
    LinRef plan0, plan2, actor0, actor2, angMu, thrMu, modeLogits, val0, val2;

    LinRef bindLin(const std::string &pref) const {
        return {w.at(pref + ".weight").data(), w.at(pref + ".bias").data()};
    }
    NormRef bindNorm(const std::string &pref) const {
        return {w.at(pref + ".weight").data(), w.at(pref + ".bias").data()};
    }

    bool loadPgc3(const char *path) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) return false;
        char magic[4] = {};
        ifs.read(magic, 4);
        if (std::memcmp(magic, "PGC3", 4) != 0) return false;
        int32_t hdr[4] = {};
        ifs.read(reinterpret_cast<char *>(hdr), sizeof(hdr));
        dNode = hdr[0];
        dEdge = hdr[1];
        nLayers = hdr[2];
        int32_t nTensors = hdr[3];
        if (dNode <= 0 || dNode > kMaxNode || dEdge <= 0 || dEdge > kMaxEdge ||
            nLayers <= 0 || nLayers > kMaxLayers) return false;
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
        plan0 = bindLin("plan_head.0");
        plan2 = bindLin("plan_head.2");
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
    static inline float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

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
        __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc0), _mm256_extractf128_ps(acc0, 1));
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
        for (int o = 0; o < outDim; ++o) out[o] = r.b[o] + dotF32(r.W + o * inDim, in, inDim);
    }

    static inline void layerNormRef(const NormRef &r, float *x, int dim) {
        float mean = 0.0f;
        for (int i = 0; i < dim; ++i) mean += x[i];
        mean /= static_cast<float>(dim);
        float var = 0.0f;
        for (int i = 0; i < dim; ++i) { float d = x[i] - mean; var += d * d; }
        float invStd = 1.0f / std::sqrt(var / static_cast<float>(dim) + 1e-5f);
        for (int i = 0; i < dim; ++i) x[i] = (x[i] - mean) * invStd * r.g[i] + r.b[i];
    }

    static void toGpuEnvV3(const Track &tr, const GameState &g, int side,
                           const ContinuousPolicyV3State *mem, mpr_gpu_v3::EnvStateV3 &ev) {
        ev = {};
        auto &e = ev.base;
        e.laps = tr.laps;
        e.numCp = tr.numCp;
        e.totalCp = tr.totalCp;
        for (int i = 0; i < tr.numCp; ++i) { e.cpX[i] = tr.cpX[i]; e.cpY[i] = tr.cpY[i]; }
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
        if (mem) {
            for (int lk = 0; lk < 2; ++lk)
                std::memcpy(ev.prevPlan[side][lk], mem->prevPlan[lk], sizeof(float) * kPlanDim);
            ev.planStreak[side] = mem->streak;
        }
    }

    // Decide continuous joint move + optionally update persistent cross-turn commitment `mem`
    JointMove decide(const Track &tr, const GameState &g, int side = 0,
                     ContinuousPolicyV3State *mem = nullptr, float *valOut = nullptr) const {
        mpr_gpu_v3::EnvStateV3 ev{};
        toGpuEnvV3(tr, g, side, mem, ev);

        bool danger[4];
        mpr_gpu_v3::computeDanger4(ev.base, danger);

        alignas(32) float xPod[4 * mpr_gpu_v3::kPodFeatDimV3];
        alignas(32) float xPair[mpr_gpu::kNumPairs * mpr_gpu::kPairFeatDim];
        mpr_gpu_v3::extractSideFeaturesV3(ev, side, mem ? 1.0f : 0.0f, xPod, xPair);

        alignas(32) float h[4 * kMaxNode], hNext[4 * kMaxNode], agg[4 * kMaxNode];
        alignas(32) float e[mpr_gpu::kNumPairs * kMaxEdge], tmp[kMaxNode], etmp[kMaxEdge];

        for (int i = 0; i < 4; ++i) {
            linearRef(podEnc0, xPod + i * mpr_gpu_v3::kPodFeatDimV3, mpr_gpu_v3::kPodFeatDimV3, tmp, dNode);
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
        alignas(32) float msgIn[kMaxNode * 2 + kMaxEdge], msgH[kMaxNode], msgOut[kMaxNode], updIn[kMaxNode * 2];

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

        // Stage 1: Predict explicit future plans for pod 0 and pod 1
        alignas(32) float baseCtx[2][4 * kMaxNode];
        alignas(32) float planVec[2][kPlanDim];
        alignas(32) float ph[kMaxNode], praw[kPlanDim];
        for (int k = 0; k < 2; ++k) {
            int mate = 1 - k;
            std::memcpy(baseCtx[k], h + k * dNode, static_cast<size_t>(dNode * 4));
            std::memcpy(baseCtx[k] + dNode, h + mate * dNode, static_cast<size_t>(dNode * 4));
            std::memcpy(baseCtx[k] + 2 * dNode, ownMean, static_cast<size_t>(dNode * 4));
            std::memcpy(baseCtx[k] + 3 * dNode, oppMean, static_cast<size_t>(dNode * 4));
            linearRef(plan0, baseCtx[k], 4 * dNode, ph, dNode);
            for (int i = 0; i < dNode; ++i) ph[i] = silu(ph[i]);
            linearRef(plan2, ph, dNode, praw, kPlanDim);
            // Squash matching _squash_plan_for_ctx
            float mx = std::max({praw[0], praw[1], praw[2], praw[3]});
            float sumE = 0.0f;
            for (int i = 0; i < 4; ++i) { planVec[k][i] = std::exp(praw[i] - mx); sumE += planVec[k][i]; }
            for (int i = 0; i < 4; ++i) planVec[k][i] /= sumE;
            for (int i = 4; i < 8; ++i) planVec[k][i] = std::tanh(praw[i]) * 2.0f;
            for (int i = 8; i < 12; ++i) planVec[k][i] = sigmoid(praw[i]);
        }

        // Update cross-turn persistent commitment EMA if provided
        if (mem) {
            mem->streak = std::min(1.0f, mem->streak + 0.1f);
            for (int k = 0; k < 2; ++k) {
                for (int d = 0; d < kPlanDim - 1; ++d)
                    mem->prevPlan[k][d] = 0.65f * planVec[k][d] + 0.35f * mem->prevPlan[k][d];
                mem->prevPlan[k][kPlanDim - 1] = mem->streak;
            }
        }

        // Stage 2: Plan-Conditioned Continuous Actor (pod k sees [baseCtx[k], planVec[k], planVec[1-k]])
        JointMove jm{};
        alignas(32) float ain[4 * kMaxNode + 2 * kPlanDim], ah1[kMaxNode], ah2[kMaxNode];
        for (int k = 0; k < 2; ++k) {
            int mate = 1 - k;
            std::memcpy(ain, baseCtx[k], static_cast<size_t>(4 * dNode * 4));
            std::memcpy(ain + 4 * dNode, planVec[k], sizeof(float) * kPlanDim);
            std::memcpy(ain + 4 * dNode + kPlanDim, planVec[mate], sizeof(float) * kPlanDim);
            linearRef(actor0, ain, 4 * dNode + 2 * kPlanDim, ah1, dNode);
            for (int i = 0; i < dNode; ++i) ah1[i] = silu(ah1[i]);
            linearRef(actor2, ah1, dNode, ah2, dNode);
            for (int i = 0; i < dNode; ++i) ah2[i] = silu(ah2[i]);

            float muA = 0.0f, muT = 0.0f, ml[3] = {};
            linearRef(angMu, ah2, dNode, &muA, 1);
            linearRef(thrMu, ah2, dNode, &muT, 1);
            linearRef(modeLogits, ah2, dNode, ml, 3);
            int globalPod = 2 * side + k;
            if (!g.pods[globalPod].boostAvail || g.pods[globalPod].shieldCd > 0) ml[1] = -1e9f;
            if (!danger[globalPod]) ml[2] = -1e9f;
            int bestMode = 0;
            if (ml[1] > ml[bestMode]) bestMode = 1;
            if (ml[2] > ml[bestMode]) bestMode = 2;

            float dAng = std::tanh(muA * 2.5f);
            float thr = 0.5f * (1.0f + std::tanh(muT * 2.5f));
            double tx = 0.0, ty = 0.0;
            int tOut = 0;
            mpr_gpu::decodeContinuousCmd(ev.base, globalPod, dAng, thr, bestMode, tx, ty, tOut);
            jm.move[k] = {tx, ty, tOut};
        }
        return jm;
    }
};

} // namespace mpr
