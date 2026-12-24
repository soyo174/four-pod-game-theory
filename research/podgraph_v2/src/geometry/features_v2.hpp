#pragma once
// L2 Zero-Drift Feature Extractor for PodGraph-v2 (X_pod[4, 64] + X_pair[12, 32]).
// Shared identically between C++ search inference and offline C++ .sp122 preprocessing.
// Strictly preserves:
//   - Team-swap symmetry (swapping {0,1} <-> {2,3} permutes pods & edges cleanly)
//   - Within-team pod-swap symmetry (zero hardcoded lead/support roles!)
//   - Exact mirror sign-flip indices for left-right reflection augmentation.
#include "../core/belief.hpp"
#include "intercept.hpp"
#include "solo_reach.hpp"

namespace mpr {

constexpr int V2_POD_DIM = 64;
constexpr int V2_PAIR_DIM = 32;
constexpr int V2_NUM_PODS = 4;
constexpr int V2_NUM_PAIRS = 12;

// Directed edge order: for i in 0..3, for j in 0..3, j != i
inline constexpr int kPairSrc[V2_NUM_PAIRS] = {0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3};
inline constexpr int kPairDst[V2_NUM_PAIRS] = {1, 2, 3, 0, 2, 3, 0, 1, 3, 0, 1, 2};
inline constexpr int kMateEdgeIdx[4] = {0, 3, 8, 11};
inline constexpr int kOppEdgeIdx[4][2] = {{1, 2}, {4, 5}, {6, 7}, {9, 10}};

// Exact reflection sign-flip indices (matches podgraph_v2_spec.md §3)
inline constexpr int kPodMirrorIdx[] = {2, 4, 7, 10, 13, 16, 19, 22, 24, 26, 46, 62};
inline constexpr int kPairMirrorIdx[] = {1, 3, 10, 20, 29};

inline void extractFeaturesV2(const Track &tr, const GameState &g, const TeamCommitment &commit,
                              const SoloReach &solo, float xPod[4][V2_POD_DIM],
                              float xPair[V2_NUM_PAIRS][V2_PAIR_DIM]) {
    const int numCp = tr.numCp;
    const int totalCp = std::max(1, tr.totalCp);
    const double invTotal = 1.0 / static_cast<double>(totalCp);

    int passed[4], pTeam[2];
    for (int i = 0; i < 4; ++i) passed[i] = g.pods[i].passedCp;
    pTeam[0] = std::max(passed[0], passed[1]);
    pTeam[1] = std::max(passed[2], passed[3]);
    const int maxPassedAll = std::max(pTeam[0], pTeam[1]);

    Vec2 fwd[4], lat[4], uC0[4], uC1[4];
    double dC0[4], dC1[4], prog[4];
    ReachEstimate reachEst[4];
    PodGeom geom[4];
    double freeTurn[4];
    bool shieldDanger[4];
    computeShieldDanger(g, shieldDanger);

    for (int i = 0; i < 4; ++i) {
        const Pod &p = g.pods[i];
        Vec2 c0 = tr.cp[p.nextCp];
        Vec2 c1 = tr.cp[(p.nextCp + 1) % numCp];
        Vec2 toC0 = c0 - podPos(p);
        Vec2 toC1 = c1 - podPos(p);
        dC0[i] = norm(toC0);
        dC1[i] = norm(toC1);
        uC0[i] = dC0[i] > 1e-9 ? toC0 * (1.0 / dC0[i]) : Vec2{0.0, 0.0};
        uC1[i] = dC1[i] > 1e-9 ? toC1 * (1.0 / dC1[i]) : Vec2{0.0, 0.0};
        if (p.angleDeg < -0.5) {
            freeTurn[i] = 1.0;
            fwd[i] = dC0[i] > 1e-9 ? uC0[i] : tr.segDir[p.nextCp];
        } else {
            freeTurn[i] = 0.0;
            fwd[i] = {fastCos(p.angleRad), fastSin(p.angleRad)};
        }
        lat[i] = {-fwd[i].y, fwd[i].x};
        prog[i] = solo.totalRemainingTurns(tr, p, &reachEst[i]);
        int remClamped = std::clamp(tr.totalCp - p.passedCp, 0, 31);
        double cd = maxD(1.0, dC0[i]);
        geom[i] = {toC0, toC0 * (1.0 / cd), fwd[i], dC0[i], cd, tr.remDist[p.nextCp][remClamped],
                   -1.0, normSq(podVel(p)), dot(toC0, podVel(p))};
    }

    double minDC0 = std::min({dC0[0], dC0[1], dC0[2], dC0[3]});
    double maxDC0 = std::max({dC0[0], dC0[1], dC0[2], dC0[3]});
    double globalDistSpan = clampD((maxDC0 - minDC0) / 20000.0, -1.0, 1.0);
    double bestProgTeam[2] = {std::min(prog[0], prog[1]), std::min(prog[2], prog[3])};

    for (int i = 0; i < 4; ++i) {
        const Pod &p = g.pods[i];
        const int tId = i / 2;
        const int uId = 1 - tId;
        const int mate = i ^ 1;
        float *f = xPod[i];

        Vec2 v = podVel(p);
        double spd = norm(v);
        int cp0 = p.nextCp;
        int cp1 = (cp0 + 1) % numCp;
        int cp2 = (cp0 + 2) % numCp;
        Vec2 d0 = tr.cp[cp0] - podPos(p), d1 = tr.cp[cp1] - podPos(p), d2 = tr.cp[cp2] - podPos(p);
        double dist0 = dC0[i], dist1 = dC1[i], dist2 = norm(d2);
        Vec2 u0 = uC0[i];
        Vec2 s0 = tr.segDir[cp0], s1 = tr.segDir[cp1];
        double seg0 = tr.segLen[cp0], seg1 = tr.segLen[cp1];

        // [0..43]: Exact PodGraph122 channels
        f[0] = static_cast<float>(clampD(spd / 1200.0, -1.0, 1.0));
        f[1] = static_cast<float>(clampD(dot(v, fwd[i]) / 1200.0, -1.0, 1.0));
        f[2] = static_cast<float>(clampD(dot(v, lat[i]) / 1200.0, -1.0, 1.0));
        f[3] = static_cast<float>(clampD(dot(u0, fwd[i]), -1.0, 1.0));
        f[4] = static_cast<float>(clampD(dot(u0, lat[i]), -1.0, 1.0));
        f[5] = static_cast<float>(freeTurn[i]);

        f[6] = static_cast<float>(clampD(dot(d0, fwd[i]) / 20000.0, -1.0, 1.0));
        f[7] = static_cast<float>(clampD(dot(d0, lat[i]) / 20000.0, -1.0, 1.0));
        f[8] = static_cast<float>(clampD(dist0 / 20000.0, -1.0, 1.0));
        f[9] = static_cast<float>(clampD(dot(d1, fwd[i]) / 20000.0, -1.0, 1.0));
        f[10] = static_cast<float>(clampD(dot(d1, lat[i]) / 20000.0, -1.0, 1.0));
        f[11] = static_cast<float>(clampD(dist1 / 20000.0, -1.0, 1.0));
        f[12] = static_cast<float>(clampD(dot(d2, fwd[i]) / 20000.0, -1.0, 1.0));
        f[13] = static_cast<float>(clampD(dot(d2, lat[i]) / 20000.0, -1.0, 1.0));
        f[14] = static_cast<float>(clampD(dist2 / 20000.0, -1.0, 1.0));

        f[15] = static_cast<float>(clampD(dot(s0, fwd[i]), -1.0, 1.0));
        f[16] = static_cast<float>(clampD(dot(s0, lat[i]), -1.0, 1.0));
        f[17] = static_cast<float>(clampD(seg0 / 20000.0, -1.0, 1.0));
        f[18] = static_cast<float>(clampD(dot(s1, fwd[i]), -1.0, 1.0));
        f[19] = static_cast<float>(clampD(dot(s1, lat[i]), -1.0, 1.0));
        f[20] = static_cast<float>(clampD(seg1 / 20000.0, -1.0, 1.0));

        double vRad = dot(v, u0);
        double vTan = v.x * (-u0.y) + v.y * u0.x;
        f[21] = static_cast<float>(clampD(vRad / 1200.0, -1.0, 1.0));
        f[22] = static_cast<float>(clampD(vTan / 1200.0, -1.0, 1.0));
        f[23] = static_cast<float>(clampD(dot(u0, s0), -1.0, 1.0));
        f[24] = static_cast<float>(clampD(cross(u0, s0), -1.0, 1.0));
        f[25] = static_cast<float>(clampD(dot(s0, s1), -1.0, 1.0));
        f[26] = static_cast<float>(clampD(cross(s0, s1), -1.0, 1.0));

        int remCpPod = std::max(0, totalCp - passed[i]);
        double remLapsRatio = static_cast<double>((remCpPod + numCp - 1) / numCp) /
                              static_cast<double>(std::max(1, tr.laps));
        f[27] = static_cast<float>(p.shieldCd / 3.0);
        f[28] = p.shieldCd == 0 ? 1.0f : 0.0f;
        f[29] = p.boostAvail ? 1.0f : 0.0f;
        f[30] = static_cast<float>(clampD(passed[i] * invTotal, -1.0, 1.0));
        f[31] = static_cast<float>(clampD((passed[i] - maxPassedAll) * invTotal, -1.0, 1.0));
        f[32] = static_cast<float>(clampD(remLapsRatio, -1.0, 1.0));

        f[33] = static_cast<float>(clampD((pTeam[tId] - pTeam[uId]) * invTotal, -1.0, 1.0));
        f[34] = static_cast<float>(clampD(g.timeout[tId] / 100.0, -1.0, 1.0));
        f[35] = static_cast<float>(clampD(g.timeout[uId] / 100.0, -1.0, 1.0));
        f[36] = static_cast<float>(clampD((totalCp - pTeam[tId]) * invTotal, -1.0, 1.0));
        f[37] = static_cast<float>(clampD((totalCp - pTeam[uId]) * invTotal, -1.0, 1.0));
        f[38] = static_cast<float>(clampD(g.turn / 500.0, -1.0, 1.0));

        f[39] = static_cast<float>(dist0 / (dist0 + 1200.0));
        f[40] = static_cast<float>(dist1 / (dist1 + 1200.0));
        f[41] = static_cast<float>(clampD(dot(v, s0) / 1200.0, -1.0, 1.0));
        f[42] = static_cast<float>(numCp / 8.0);
        f[43] = static_cast<float>(globalDistSpan);

        // [44..57]: New high-signal V125.1 / V118 / survival geometry channels
        f[44] = static_cast<float>(clampD(reachEst[i].eta / 15.0, 0.0, 2.5));
        f[45] = static_cast<float>(clampD(dot(reachEst[i].axis, fwd[i]), -1.0, 1.0));
        f[46] = static_cast<float>(clampD(dot(reachEst[i].axis, lat[i]), -1.0, 1.0));
        f[47] = static_cast<float>(clampD(prog[i] / 30.0, -0.5, 3.0));
        f[48] = static_cast<float>(minD(2.5, geom[i].futureDist / 30000.0));
        f[49] = static_cast<float>(clampD((bestProgTeam[uId] - bestProgTeam[tId]) / 15.0, -3.0, 3.0));
        f[50] = static_cast<float>(clampD((prog[mate] - prog[i]) / 15.0, -2.0, 2.0));

        double miss1 = std::sqrt(driftClosestSq(p, geom[i], 1.85));
        double miss3 = std::sqrt(driftClosestSq(p, geom[i], 3.186625));
        double miss4 = std::sqrt(driftClosestSq(p, geom[i], 4.15));
        f[51] = static_cast<float>(minD(2.0, miss1 / 1200.0));
        f[52] = static_cast<float>(minD(2.0, miss3 / 1200.0));
        f[53] = static_cast<float>(minD(2.0, miss4 / 1200.0));
        f[54] = miss3 < 555.0 ? 1.0f : 0.0f;

        f[55] = shieldDanger[i] ? 1.0f : 0.0f;
        f[56] = remCpPod <= 1 ? 1.0f : 0.0f;
        f[57] = static_cast<float>(clampD((g.timeout[tId] - reachEst[i].eta) / 100.0, -1.0, 1.0));

        // [58..63]: Explicit cross-turn commitment prev_plan (zero if invalid)
        const PodCommitment &cm = commit.pod[i];
        if (cm.valid) {
            Vec2 dg = cm.goalWorld - podPos(p);
            f[58] = cm.roleRun;
            f[59] = cm.roleIntercept;
            f[60] = static_cast<float>(clampD(cm.commitAge / 15.0, 0.0, 1.0));
            f[61] = static_cast<float>(clampD(dot(dg, fwd[i]) / 6000.0, -2.0, 2.0));
            f[62] = static_cast<float>(clampD(dot(dg, lat[i]) / 6000.0, -2.0, 2.0));
            f[63] = 1.0f;
        } else {
            f[58] = f[59] = f[60] = f[61] = f[62] = f[63] = 0.0f;
        }
    }

    // Precompute symmetric pairwise kinematics ONCE per unordered pair {a, b} (6 pairs instead of 12!)
    struct PairSym {
        double dist, invD, pv, cpa8, tHit8, cpa1, cpa3, t3, crossPv, normalClose;
        float invM;
    };
    PairSym ps[4][4] = {};
    for (int a = 0; a < 4; ++a) {
        for (int b = a + 1; b < 4; ++b) {
            const Pod &pa = g.pods[a], &pb = g.pods[b];
            Vec2 relP = podPos(pb) - podPos(pa);
            Vec2 closeV = podVel(pa) - podVel(pb);
            double distSq = normSq(relP);
            double dist = std::sqrt(distSq);
            double invD = 1.0 / maxD(1.0, dist);
            double vSq = normSq(closeV);
            double pv = dot(relP, closeV);
            double tCpa = vSq > 1e-6 ? pv / vSq : 0.0;
            double t8 = clampD(tCpa, 0.0, 8.0);
            double t1 = clampD(tCpa, 0.0, 1.0);
            double t3 = clampD(tCpa, 0.0, 3.0);
            double cpa8 = norm(relP - closeV * t8);
            double cpa1 = (t1 == t8) ? cpa8 : norm(relP - closeV * t1);
            double cpa3 = (t3 == t8) ? cpa8 : ((t3 == t1) ? cpa1 : norm(relP - closeV * t3));
            double tHit8 = 1.0;
            if (dist <= CONTACT_DIST) {
                tHit8 = 0.0;
            } else if (pv > 0.0 && vSq > 1e-6) {
                double c = distSq - CONTACT_DIST_SQ;
                double disc = pv * pv - vSq * c;
                if (disc >= 0.0) {
                    double th = (pv - std::sqrt(disc)) / vSq;
                    if (th >= 0.0 && th <= 8.0) tHit8 = th / 8.0;
                }
            }
            double cr = cross(relP, closeV);
            double nc = pv * invD;
            float invM = (pa.shieldCd == 3 ? 0.1f : 1.0f) + (pb.shieldCd == 3 ? 0.1f : 1.0f);
            ps[a][b] = {dist, invD, pv, cpa8, tHit8, cpa1, cpa3, t3, cr, nc, invM};
            ps[b][a] = {dist, invD, pv, cpa8, tHit8, cpa1, cpa3, t3, cr, nc, invM};
        }
    }

    // Directed edges i -> j
    for (int eIdx = 0; eIdx < V2_NUM_PAIRS; ++eIdx) {
        int i = kPairSrc[eIdx], j = kPairDst[eIdx];
        const Pod &pi = g.pods[i], &pj = g.pods[j];
        const PairSym &sym = ps[i][j];
        float *e = xPair[eIdx];

        Vec2 relP = podPos(pj) - podPos(pi);
        Vec2 relV = podVel(pj) - podVel(pi);
        Vec2 iC0 = tr.cp[pi.nextCp];
        Vec2 uIC0 = uC0[i];
        Vec2 jToIC0 = iC0 - podPos(pj);
        double projLong = dot(relP, uIC0);
        double projLat = relP.x * (-uIC0.y) + relP.y * uIC0.x;

        // [0..15]: Exact PodGraph122 edge channels
        e[0] = static_cast<float>(clampD(dot(relP, fwd[i]) / 20000.0, -1.0, 1.0));
        e[1] = static_cast<float>(clampD(dot(relP, lat[i]) / 20000.0, -1.0, 1.0));
        e[2] = static_cast<float>(clampD(dot(relV, fwd[i]) / 1200.0, -1.0, 1.0));
        e[3] = static_cast<float>(clampD(dot(relV, lat[i]) / 1200.0, -1.0, 1.0));
        e[4] = static_cast<float>(clampD(sym.dist / 20000.0, -1.0, 1.0));
        e[5] = static_cast<float>(clampD(sym.normalClose / 1200.0, -1.0, 1.0));
        e[6] = static_cast<float>(clampD(sym.cpa8 / 20000.0, -1.0, 1.0));
        e[7] = static_cast<float>(clampD(sym.tHit8, 0.0, 1.0));
        e[8] = static_cast<float>(clampD(norm(jToIC0) / 20000.0, -1.0, 1.0));
        e[9] = static_cast<float>(clampD(projLong / 20000.0, -1.0, 1.0));
        e[10] = static_cast<float>(clampD(projLat / 20000.0, -1.0, 1.0));
        e[11] = static_cast<float>(pi.shieldCd / 3.0);
        e[12] = static_cast<float>(pj.shieldCd / 3.0);
        e[13] = static_cast<float>(clampD((passed[j] - passed[i]) * invTotal, -1.0, 1.0));
        e[14] = ((i / 2) == (j / 2)) ? 1.0f : 0.0f;
        e[15] = pj.boostAvail ? 1.0f : 0.0f;

        // [16..20]: Short-horizon collision geometry (closing V118 gap)
        e[16] = static_cast<float>(minD(2.5, sym.cpa1 / 3000.0));
        e[17] = sym.cpa1 < 920.0 ? 1.0f : 0.0f;
        e[18] = static_cast<float>(minD(2.5, sym.cpa3 / 3000.0));
        e[19] = static_cast<float>(sym.t3 / 3.0);
        e[20] = static_cast<float>(clampD((sym.crossPv * sym.invD) / 800.0, -2.0, 2.0));

        // [21..25]: four-pod-game-theory interception geometry
        double relNextSq = normSq(relP + relV);
        double satRad = 3205.0 + (pj.boostAvail ? 650.0 : 200.0);
        if (relNextSq >= satRad * satRad && sym.dist >= 3205.0) {
            e[21] = 2.0f;
        } else {
            double mhMargin = computeMustHitMargin(pi, podVel(pi), pj, pj.boostAvail);
            e[21] = static_cast<float>(clampD(mhMargin / 1200.0, -2.0, 2.0));
        }
        e[22] = mayCollideWithinTurn(pi, pj, 200.0) ? 1.0f : 0.0f;
        e[23] = mayCollideWithinTurn(pi, pj, pj.boostAvail ? 650.0 : 200.0) ? 1.0f : 0.0f;
        double j0 = sym.normalClose / static_cast<double>(sym.invM);
        e[24] = j0 >= 120.0 ? 1.0f : 0.0f;
        e[25] = static_cast<float>(clampD(sym.normalClose / 1200.0, -2.0, 2.0));

        // [26..29]: Guarding & early positioning relative to j's C0 & C1
        Vec2 jC0 = tr.cp[pj.nextCp];
        Vec2 jC1 = tr.cp[(pj.nextCp + 1) % numCp];
        Vec2 iToJC0 = jC0 - podPos(pi);
        Vec2 iToJC1 = jC1 - podPos(pi);
        double dItoJC1 = norm(iToJC1);
        Vec2 fromJC1toI = dItoJC1 > 1e-9 ? (podPos(pi) - jC1) * (1.0 / dItoJC1) : Vec2{0.0, 0.0};
        e[26] = static_cast<float>(minD(2.5, dItoJC1 / 8000.0));
        e[27] = static_cast<float>(clampD(dot(fromJC1toI, uC1[j] * -1.0), -1.0, 1.0));
        e[28] = static_cast<float>(clampD(dot(iToJC0, fwd[i]) / 6000.0, -2.5, 2.5));
        e[29] = static_cast<float>(clampD(dot(iToJC0, lat[i]) / 6000.0, -2.5, 2.5));

        // [30..31]: Relative pace & shield readiness
        e[30] = static_cast<float>(clampD((reachEst[j].eta - reachEst[i].eta) / 15.0, -1.0, 1.0));
        e[31] = pj.shieldCd == 0 ? 1.0f : 0.0f;
    }
}

inline void mirrorFeaturesV2(float xPod[4][V2_POD_DIM], float xPair[V2_NUM_PAIRS][V2_PAIR_DIM]) {
    for (int i = 0; i < 4; ++i) {
        for (int idx : kPodMirrorIdx) xPod[i][idx] = -xPod[i][idx];
    }
    for (int e = 0; e < V2_NUM_PAIRS; ++e) {
        for (int idx : kPairMirrorIdx) xPair[e][idx] = -xPair[e][idx];
    }
}

} // namespace mpr
