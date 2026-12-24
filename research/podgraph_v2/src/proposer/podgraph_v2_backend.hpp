#pragma once
// L3 PodGraph-v2 Plan-Conditioned Relational Network Backend (C++17 Reference + AVX2-ready Layout).
// Implements podgraph_v2_spec.md:
//   - Inputs: X_pod[4, 64], X_pair[12, 32] (exact 32-wide alignment)
//   - Backbone: H in {64, 96}, R = 32, L = 2 layers of gated Mate/Opp message passing
//   - Strictly anti-symmetric W/D/L value head (value[0] == -value[1], pod-swap invariant)
//   - Explicit Team Intent z_T (32) -> Plan_A / Plan_B (16 each) -> Plan-Conditioned Policy (50) + Action Scorer
#include "../geometry/features_v2.hpp"
#include "model.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace mpr {

struct LinearF32 {
    int inDim = 0;
    int outDim = 0;
    std::vector<float> w; // [outDim * inDim], row-major
    std::vector<float> b; // [outDim]

    void init(int inD, int outD, float fillVal = 0.0f) {
        inDim = inD;
        outDim = outD;
        w.assign(static_cast<size_t>(outD) * inD, fillVal);
        b.assign(static_cast<size_t>(outD), 0.0f);
    }

    void forward(const float *x, float *y) const {
        for (int o = 0; o < outDim; ++o) {
            const float *row = &w[static_cast<size_t>(o) * inDim];
            float acc = b[o];
            for (int i = 0; i < inDim; ++i) acc += row[i] * x[i];
            y[o] = acc;
        }
    }
};

__attribute__((always_inline)) inline float hardSigmoid(float x) {
    float t = (x + 3.0f) * (1.0f / 6.0f);
    return t < 0.0f ? 0.0f : (t > 1.0f ? 1.0f : t);
}

__attribute__((always_inline)) inline float hardSwish(float x) {
    return x * hardSigmoid(x);
}

struct PodGraphV2Config {
    int H = 96;          // 64 (Fast) or 96 (Std), must be multiple of R=32
    int R = 32;          // Edge embedding width
    int L = 2;           // Message passing layers
    int valHidden = 64;  // Shared anti-symmetric value hidden dim
    int polHidden = 96;  // Plan-conditioned discrete policy hidden dim (64 for Fast, 96 for Std)
    int intentDim = 32;  // Team tactical intent z_T dim
    int planHidden = 32; // Pod plan hidden dim
};

struct PodGraphV2Backend final : public IModel {
    PodGraphV2Config cfg;

    // Backbone
    LinearF32 linPod;                // 64 -> H
    LinearF32 linPair;               // 32 -> R
    std::vector<LinearF32> linMate;  // L x (H+R -> H)
    std::vector<LinearF32> linOpp;   // L x (H+R -> H)
    LinearF32 linTeam;               // 4H -> H

    // Strictly anti-symmetric Value Head
    LinearF32 linVal;                // 2H -> valHidden
    std::vector<float> valW, valD;   // [valHidden]
    float valBiasW = 0.0f, valBiasD = 0.0f;
    float valProgSkip = 0.0f;        // symmetric skip weight on prog_diff_team

    // Team Tactical Intent + Explicit Pod Future Plan + Plan-Conditioned Policy (Track A)
    LinearF32 linIntent;             // H -> intentDim (32)
    LinearF32 linPlan1;              // (H + intentDim) -> planHidden (32)
    LinearF32 linPlan2;              // planHidden -> 16
    LinearF32 linPol1;               // (3H + intentDim + 32) -> polHidden
    LinearF32 linPol2;               // polHidden -> 50

    // Track B: Action-Conditioned Candidate Scorer
    LinearF32 linQuery;              // (H + intentDim + 32) -> 32
    LinearF32 linAct1;               // 16 -> 32
    LinearF32 linAct2;               // 32 -> 32
    LinearF32 linSyn;                // 32 -> 32 (bilinear synergy k0^T W_syn k1)

    bool loaded = false;

    void allocate(const PodGraphV2Config &c) {
        cfg = c;
        const int H = cfg.H, R = cfg.R, L = cfg.L;
        linPod.init(V2_POD_DIM, H);
        linPair.init(V2_PAIR_DIM, R);
        linMate.resize(L);
        linOpp.resize(L);
        for (int l = 0; l < L; ++l) {
            linMate[l].init(H + R, H);
            linOpp[l].init(H + R, H);
        }
        linTeam.init(4 * H, H);
        linVal.init(2 * H, cfg.valHidden);
        valW.assign(cfg.valHidden, 0.0f);
        valD.assign(cfg.valHidden, 0.0f);

        linIntent.init(H, cfg.intentDim);
        linPlan1.init(H + cfg.intentDim, cfg.planHidden);
        linPlan2.init(cfg.planHidden, V2_PLAN_DIM);
        linPol1.init(3 * H + cfg.intentDim + 2 * V2_PLAN_DIM, cfg.polHidden);
        linPol2.init(cfg.polHidden, 50);

        linQuery.init(H + cfg.intentDim + 2 * V2_PLAN_DIM, V2_QUERY_DIM);
        linAct1.init(V2_ACT_FEAT_DIM, V2_QUERY_DIM);
        linAct2.init(V2_QUERY_DIM, V2_QUERY_DIM);
        linSyn.init(V2_QUERY_DIM, V2_QUERY_DIM);
        loaded = true;
    }

    bool loadBinary(const char *path) {
        std::FILE *fp = std::fopen(path, "rb");
        if (!fp) return false;
        char magic[4] = {};
        int32_t hdr[8] = {};
        if (std::fread(magic, 1, 4, fp) != 4 || std::memcmp(magic, "PGV2", 4) != 0 ||
            std::fread(hdr, sizeof(int32_t), 8, fp) != 8 || hdr[0] != 1) {
            std::fclose(fp);
            return false;
        }
        PodGraphV2Config c;
        c.H = hdr[1];
        c.R = hdr[2];
        c.L = hdr[3];
        c.valHidden = hdr[4];
        c.polHidden = hdr[5];
        c.intentDim = hdr[6];
        c.planHidden = hdr[7];
        allocate(c);

        auto readVec = [&](std::vector<float> &v) -> bool {
            return std::fread(v.data(), sizeof(float), v.size(), fp) == v.size();
        };
        auto readLin = [&](LinearF32 &L) -> bool { return readVec(L.w) && readVec(L.b); };

        bool ok = readLin(linPod) && readLin(linPair);
        for (int l = 0; l < cfg.L && ok; ++l) ok = readLin(linMate[l]) && readLin(linOpp[l]);
        ok = ok && readLin(linTeam) && readLin(linVal) && readVec(valW) && readVec(valD);
        float scalars[3] = {};
        ok = ok && (std::fread(scalars, sizeof(float), 3, fp) == 3);
        valBiasW = scalars[0];
        valBiasD = scalars[1];
        valProgSkip = scalars[2];
        ok = ok && readLin(linIntent) && readLin(linPlan1) && readLin(linPlan2) &&
             readLin(linPol1) && readLin(linPol2) && readLin(linQuery) && readLin(linAct1) &&
             readLin(linAct2) && readLin(linSyn);
        std::fclose(fp);
        loaded = ok;
        return ok;
    }

    size_t parameterCount() const {
        auto cnt = [](const LinearF32 &L) -> size_t { return L.w.size() + L.b.size(); };
        size_t total = cnt(linPod) + cnt(linPair) + cnt(linTeam) + cnt(linVal) +
                       valW.size() + valD.size() + 3 + cnt(linIntent) + cnt(linPlan1) +
                       cnt(linPlan2) + cnt(linPol1) + cnt(linPol2) + cnt(linQuery) +
                       cnt(linAct1) + cnt(linAct2) + cnt(linSyn);
        for (const auto &m : linMate) total += cnt(m);
        for (const auto &o : linOpp) total += cnt(o);
        return total;
    }

    void runBackbone(const float xPod[4][V2_POD_DIM], const float xPair[V2_NUM_PAIRS][V2_PAIR_DIM],
                     float hOut[4][96], float eTeam[2][96]) const {
        const int H = cfg.H, R = cfg.R, L = cfg.L;
        float h[4][96] = {};
        float e[V2_NUM_PAIRS][32] = {};
        for (int i = 0; i < 4; ++i) {
            linPod.forward(xPod[i], h[i]);
            for (int k = 0; k < H; ++k) h[i][k] = hardSwish(h[i][k]);
        }
        for (int p = 0; p < V2_NUM_PAIRS; ++p) {
            linPair.forward(xPair[p], e[p]);
            for (int k = 0; k < R; ++k) e[p][k] = hardSwish(e[p][k]);
        }

        float msg[V2_NUM_PAIRS][128] = {};
        float aBuf[96] = {}, bBuf[96] = {}, oppAgg[128] = {};
        float hNext[4][96] = {};

        for (int l = 0; l < L; ++l) {
            for (int p = 0; p < V2_NUM_PAIRS; ++p) {
                int dst = kPairDst[p];
                for (int k = 0; k < H; ++k) {
                    msg[p][k] = h[dst][k] * hardSigmoid(e[p][k % R]);
                }
                for (int k = 0; k < R; ++k) msg[p][H + k] = e[p][k];
            }
            for (int i = 0; i < 4; ++i) {
                linMate[l].forward(msg[kMateEdgeIdx[i]], aBuf);
                int e0 = kOppEdgeIdx[i][0], e1 = kOppEdgeIdx[i][1];
                for (int k = 0; k < H + R; ++k) {
                    float m0 = msg[e0][k], m1 = msg[e1][k];
                    float avg = 0.5f * (m0 + m1);
                    float mx = m0 > m1 ? m0 : m1;
                    oppAgg[k] = 0.5f * (avg + mx);
                }
                linOpp[l].forward(oppAgg, bBuf);
                for (int k = 0; k < H; ++k) {
                    hNext[i][k] = h[i][k] + (aBuf[k] + bBuf[k]) * hardSigmoid(aBuf[k] - bBuf[k]);
                }
            }
            for (int i = 0; i < 4; ++i)
                for (int k = 0; k < H; ++k) h[i][k] = hNext[i][k];
        }

        // Team permutation-invariant pooling A_T = [h_a + h_b, |h_a - h_b|]
        float aTeam[2][192] = {};
        for (int t = 0; t < 2; ++t) {
            int p0 = 2 * t, p1 = 2 * t + 1;
            for (int k = 0; k < H; ++k) {
                aTeam[t][k] = h[p0][k] + h[p1][k];
                aTeam[t][H + k] = std::fabs(h[p0][k] - h[p1][k]);
            }
        }
        float catTU[384] = {}, catUT[384] = {};
        for (int k = 0; k < 2 * H; ++k) {
            catTU[k] = aTeam[0][k];
            catTU[2 * H + k] = aTeam[1][k];
            catUT[k] = aTeam[1][k];
            catUT[2 * H + k] = aTeam[0][k];
        }
        linTeam.forward(catTU, eTeam[0]);
        linTeam.forward(catUT, eTeam[1]);
        for (int t = 0; t < 2; ++t)
            for (int k = 0; k < H; ++k) eTeam[t][k] = hardSwish(eTeam[t][k]);
        for (int i = 0; i < 4; ++i)
            for (int k = 0; k < H; ++k) hOut[i][k] = h[i][k];
    }

    float evalValueFromTeams(const float eTeam[2][96], float progDiffTeam0) const {
        const int H = cfg.H;
        float cat01[192] = {}, cat10[192] = {};
        for (int k = 0; k < H; ++k) {
            cat01[k] = eTeam[0][k];
            cat01[H + k] = eTeam[1][k];
            cat10[k] = eTeam[1][k];
            cat10[H + k] = eTeam[0][k];
        }
        float u01[64] = {}, u10[64] = {};
        linVal.forward(cat01, u01);
        linVal.forward(cat10, u10);
        for (int k = 0; k < cfg.valHidden; ++k) {
            u01[k] = hardSwish(u01[k]);
            u10[k] = hardSwish(u10[k]);
        }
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

    float evalValue(const Track &tr, const GameState &g, const TeamCommitment &commit,
                    const SoloReach &solo) const override {
        if (g.terminal) return g.winner == RESULT_DRAW ? 0.0f : (g.winner == 0 ? 1.0f : -1.0f);
        float xPod[4][V2_POD_DIM], xPair[V2_NUM_PAIRS][V2_PAIR_DIM];
        extractFeaturesV2(tr, g, commit, solo, xPod, xPair);
        float h[4][96], eTeam[2][96];
        runBackbone(xPod, xPair, h, eTeam);
        // Team 0 progDiff is xPod[0][49] (identical for pod 0 and pod 1; exact negative for team 1)
        float v = evalValueFromTeams(eTeam, xPod[0][49]);
        applyTimeoutShaping(tr, g, v);
        return static_cast<float>(clampD(v, -1.0, 1.0));
    }

    void evalTeamPolicyBranch(const float h[4][96], const float eTeam[2][96], const float zTeam[32],
                              const float planLead[V2_PLAN_DIM], const float planSup[V2_PLAN_DIM],
                              int t, int leadPod, int supPod, float outLogits50[50]) const {
        const int H = cfg.H, I = cfg.intentDim;
        float polIn[384] = {}, polHid[96] = {};
        int pos = 0;
        for (int k = 0; k < H; ++k) polIn[pos++] = eTeam[t][k];
        for (int k = 0; k < I; ++k) polIn[pos++] = zTeam[k];
        for (int k = 0; k < H; ++k) polIn[pos++] = h[leadPod][k];
        for (int k = 0; k < H; ++k) polIn[pos++] = h[supPod][k];
        for (int k = 0; k < V2_PLAN_DIM; ++k) polIn[pos++] = planLead[k];
        for (int k = 0; k < V2_PLAN_DIM; ++k) polIn[pos++] = planSup[k];
        linPol1.forward(polIn, polHid);
        for (int k = 0; k < cfg.polHidden; ++k) polHid[k] = hardSwish(polHid[k]);
        linPol2.forward(polHid, outLogits50);
    }

    bool evalSidePolicy(const Track &tr, const GameState &g, int side,
                        const TeamCommitment &commit, const SoloReach &solo,
                        float outLogits50[50]) const override {
        float xPod[4][V2_POD_DIM], xPair[V2_NUM_PAIRS][V2_PAIR_DIM];
        extractFeaturesV2(tr, g, commit, solo, xPod, xPair);
        float h[4][96], eTeam[2][96];
        runBackbone(xPod, xPair, h, eTeam);
        const int H = cfg.H, I = cfg.intentDim;
        float zTeam[32] = {}, planIn[128] = {}, planHid[32] = {}, pA[V2_PLAN_DIM], pB[V2_PLAN_DIM];
        linIntent.forward(eTeam[side], zTeam);
        for (int k = 0; k < I; ++k) zTeam[k] = hardSwish(zTeam[k]);
        int ord[4];
        assignRoles(tr, g, side, ord);
        for (int idx = 0; idx < 2; ++idx) {
            int p = ord[idx];
            for (int k = 0; k < H; ++k) planIn[k] = h[p][k];
            for (int k = 0; k < I; ++k) planIn[H + k] = zTeam[k];
            linPlan1.forward(planIn, planHid);
            for (int k = 0; k < cfg.planHidden; ++k) planHid[k] = hardSwish(planHid[k]);
            linPlan2.forward(planHid, idx == 0 ? pA : pB);
        }
        evalTeamPolicyBranch(h, eTeam, zTeam, pA, pB, side, ord[0], ord[1], outLogits50);
        return true;
    }

    bool evalSidePolicyDual(const Track &tr, const GameState &g, int side,
                            const TeamCommitment &commit, const SoloReach &solo,
                            float outLogits01[50], float outLogits10[50]) const override {
        float xPod[4][V2_POD_DIM], xPair[V2_NUM_PAIRS][V2_PAIR_DIM];
        extractFeaturesV2(tr, g, commit, solo, xPod, xPair);
        float h[4][96], eTeam[2][96];
        runBackbone(xPod, xPair, h, eTeam);
        const int H = cfg.H, I = cfg.intentDim;
        float zTeam[32] = {}, planIn[128] = {}, planHid[32] = {}, p0[V2_PLAN_DIM], p1[V2_PLAN_DIM];
        linIntent.forward(eTeam[side], zTeam);
        for (int k = 0; k < I; ++k) zTeam[k] = hardSwish(zTeam[k]);
        int a = 2 * side, b = 2 * side + 1;
        for (int idx = 0; idx < 2; ++idx) {
            int p = idx == 0 ? a : b;
            for (int k = 0; k < H; ++k) planIn[k] = h[p][k];
            for (int k = 0; k < I; ++k) planIn[H + k] = zTeam[k];
            linPlan1.forward(planIn, planHid);
            for (int k = 0; k < cfg.planHidden; ++k) planHid[k] = hardSwish(planHid[k]);
            linPlan2.forward(planHid, idx == 0 ? p0 : p1);
        }
        evalTeamPolicyBranch(h, eTeam, zTeam, p0, p1, side, a, b, outLogits01);
        evalTeamPolicyBranch(h, eTeam, zTeam, p1, p0, side, b, a, outLogits10);
        return true;
    }

    void evalFull(const Track &tr, const GameState &g, const TeamCommitment &commit,
                  const SoloReach &solo, ModelEval &out) const override {
        out = {};
        float xPod[4][V2_POD_DIM], xPair[V2_NUM_PAIRS][V2_PAIR_DIM];
        extractFeaturesV2(tr, g, commit, solo, xPod, xPair);
        float h[4][96], eTeam[2][96];
        runBackbone(xPod, xPair, h, eTeam);
        float v0 = g.terminal
                       ? (g.winner == RESULT_DRAW ? 0.0f : (g.winner == 0 ? 1.0f : -1.0f))
                       : evalValueFromTeams(eTeam, xPod[0][49]);
        if (!g.terminal) applyTimeoutShaping(tr, g, v0);
        out.value[0] = static_cast<float>(clampD(v0, -1.0, 1.0));
        out.value[1] = -out.value[0];

        const int H = cfg.H, I = cfg.intentDim;
        float zTeam[2][32] = {};
        for (int t = 0; t < 2; ++t) {
            linIntent.forward(eTeam[t], zTeam[t]);
            for (int k = 0; k < I; ++k) zTeam[t][k] = hardSwish(zTeam[t][k]);
        }

        // Generate explicit 16-dim Plan_i for each pod i in 0..3
        float planIn[128] = {}, planHid[32] = {};
        for (int i = 0; i < 4; ++i) {
            int t = i / 2;
            for (int k = 0; k < H; ++k) planIn[k] = h[i][k];
            for (int k = 0; k < I; ++k) planIn[H + k] = zTeam[t][k];
            linPlan1.forward(planIn, planHid);
            for (int k = 0; k < cfg.planHidden; ++k) planHid[k] = hardSwish(planHid[k]);
            linPlan2.forward(planHid, out.podPlan[i]);
        }

        // Plan-Conditioned Discrete Policy Head (Track A) & Scorer Queries (Track B)
        float polIn[384] = {}, polHid[96] = {};
        for (int t = 0; t < 2; ++t) {
            int a = 2 * t, b = 2 * t + 1;
            int pos = 0;
            for (int k = 0; k < H; ++k) polIn[pos++] = eTeam[t][k];
            for (int k = 0; k < I; ++k) polIn[pos++] = zTeam[t][k];
            for (int k = 0; k < H; ++k) polIn[pos++] = h[a][k];
            for (int k = 0; k < H; ++k) polIn[pos++] = h[b][k];
            for (int k = 0; k < V2_PLAN_DIM; ++k) polIn[pos++] = out.podPlan[a][k];
            for (int k = 0; k < V2_PLAN_DIM; ++k) polIn[pos++] = out.podPlan[b][k];
            linPol1.forward(polIn, polHid);
            for (int k = 0; k < cfg.polHidden; ++k) polHid[k] = hardSwish(polHid[k]);
            linPol2.forward(polHid, out.discreteLogits[t]);

            // Track B per-pod queries conditioned on own plan & mate plan
            float qIn[160] = {};
            for (int pIdx : {a, b}) {
                int mate = pIdx ^ 1;
                int qp = 0;
                for (int k = 0; k < H; ++k) qIn[qp++] = h[pIdx][k];
                for (int k = 0; k < I; ++k) qIn[qp++] = zTeam[t][k];
                for (int k = 0; k < V2_PLAN_DIM; ++k) qIn[qp++] = out.podPlan[pIdx][k];
                for (int k = 0; k < V2_PLAN_DIM; ++k) qIn[qp++] = out.podPlan[mate][k];
                linQuery.forward(qIn, out.podQuery[pIdx]);
            }
        }
        out.hasDiscrete = true;
        out.hasPlan = true;
        out.hasScorer = true;
    }

    float scoreCandidate(const ModelEval &ev, int side, const ActionFeat &a0,
                         const ActionFeat &a1) const override {
        if (!ev.hasScorer) return 0.0f;
        float h0[V2_QUERY_DIM], h1[V2_QUERY_DIM], k0[V2_QUERY_DIM], k1[V2_QUERY_DIM],
            wk1[V2_QUERY_DIM];
        linAct1.forward(a0.v, h0);
        linAct1.forward(a1.v, h1);
        for (int i = 0; i < V2_QUERY_DIM; ++i) {
            h0[i] = hardSwish(h0[i]);
            h1[i] = hardSwish(h1[i]);
        }
        linAct2.forward(h0, k0);
        linAct2.forward(h1, k1);
        linSyn.forward(k1, wk1);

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
