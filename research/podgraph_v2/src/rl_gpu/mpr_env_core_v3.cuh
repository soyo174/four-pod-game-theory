#pragma once
// v3 Bit-Exact GPU/CPU Four-Pod Continuous Combat Physics + Persistent Plan Commitment.
// Fixes all 3 root causes diagnosed from v2 replays:
//   1. Exact quadratic contact-disk `mayCollideWithinTurn` -> SHIELD masked ONLY to real collision turns!
//   2. Persistent cross-turn team commitment `prevPlan[2][2][12]` stored inside EnvStateV3!
//   3. Built-in 2-role Combat Heuristic (1 Runner + 1 Heavy-Shield Blocker/Escort) to break solo-racing traps!

#include "mpr_env_core.cuh"

namespace mpr_gpu_v3 {

using namespace mpr_gpu;

constexpr int kPlanDim = 12;
constexpr int kPodFeatDimV3 = kPodFeatDim + kPlanDim; // 36 + 12 = 48
constexpr int kKinDim = 10;                           // raw per-pod kinematics for exact 4-turn Plan_GT

struct EnvStateV3 {
    EnvState base;
    float prevPlan[2][2][kPlanDim]; // [side][localPod][12] persistent cross-turn plan commitment
    float planStreak[2];            // normalized commitment continuity per side
};

// Exact necessary & sufficient quadratic contact-disk test (identical to src/core/contact.hpp!)
MPR_HD bool mayCollideWithinTurn(const PodState &x, const PodState &y, double margin) {
    double dx = x.x - y.x, dy = x.y - y.y;
    double rx = x.vx - y.vx, ry = x.vy - y.vy;
    double c = dx * dx + dy * dy - kContactDistSq;
    if (c <= 0.0) return true;
    double a = rx * rx + ry * ry - margin * margin;
    double b = (dx * rx + dy * ry) - kContactDist * margin;
    return (a + 2.0 * b + c <= 0.0) || (a > 1e-6 && b < 0.0 && -b < a && a * c <= b * b);
}

MPR_HD void computeDanger4(const EnvState &e, bool danger[4]) {
    danger[0] = danger[1] = danger[2] = danger[3] = false;
    for (int i = 0; i < 4; ++i) {
        for (int j = i + 1; j < 4; ++j) {
            if (danger[i] && danger[j]) continue;
            const PodState &a = e.pods[i];
            const PodState &b = e.pods[j];
            bool sameTeam = (i >> 1) == (j >> 1);
            if (!danger[i]) {
                double m = (sameTeam || b.shieldCd > 0) ? 0.0 : (b.boostAvail ? 650.0 : 200.0);
                if (mayCollideWithinTurn(a, b, m)) danger[i] = true;
            }
            if (!danger[j]) {
                double m = (sameTeam || a.shieldCd > 0) ? 0.0 : (a.boostAvail ? 650.0 : 200.0);
                if (mayCollideWithinTurn(b, a, m)) danger[j] = true;
            }
        }
    }
}

MPR_HD void resetEnvV3(EnvStateV3 &ev, double prestepProb) {
    resetEnv(ev.base, prestepProb);
    for (int s = 0; s < 2; ++s) {
        ev.planStreak[s] = 0.0f;
        for (int k = 0; k < 2; ++k) {
            for (int d = 0; d < kPlanDim; ++d) ev.prevPlan[s][k][d] = 0.0f;
        }
    }
}

MPR_HD void writeLegalMaskV3(const EnvState &e, int side, const bool danger[4], float *maskOut) {
    for (int k = 0; k < 2; ++k) {
        int pk = side * 2 + k;
        const PodState &p = e.pods[pk];
        maskOut[k * 3 + 0] = 1.0f;                                          // THRUST
        maskOut[k * 3 + 1] = (p.boostAvail && p.shieldCd == 0) ? 1.0f : 0.0f; // BOOST
        maskOut[k * 3 + 2] = danger[pk] ? 1.0f : 0.0f;                      // SHIELD ONLY WHEN COLLISION POSSIBLE!
    }
}

// Extract 48-dim per-pod features (36 kinematics + 12 persistent own commitment; 0 for hidden enemy commitment)
MPR_HD void extractSideFeaturesV3(const EnvStateV3 &ev, int side, float dropCommitMask,
                                  float *podOut, float *pairOut) {
    float tmpPod[4 * kPodFeatDim];
    extractSideFeatures(ev.base, side, tmpPod, pairOut);
    for (int i = 0; i < 4; ++i) {
        float *dst = podOut + i * kPodFeatDimV3;
        const float *src = tmpPod + i * kPodFeatDim;
        for (int c = 0; c < kPodFeatDim; ++c) dst[c] = src[c];
        if (i < 2 && dropCommitMask > 0.5f) {
            for (int c = 0; c < kPlanDim; ++c) dst[kPodFeatDim + c] = ev.prevPlan[side][i][c];
        } else {
            for (int c = 0; c < kPlanDim; ++c) dst[kPodFeatDim + c] = 0.0f;
        }
    }
}

// Built-in Ruthless 2-Role Combat Heuristic (1 Apex-Cutting Runner + 1 Heavy-Shield Blocker/Escort!)
// Designed to imitate v69eq's 15-25 shields/game street-fighting tempo right inside the CUDA kernel.
MPR_HD void combatHeuristicAction(const EnvState &e, int k, const bool danger[4],
                                  float &dAngOut, float &thrOut, int &modeOut) {
    int side = k >> 1;
    int mate = k ^ 1;
    int oppBase = (1 - side) * 2;
    int ownLead = comparePods(e, side * 2 + 1, side * 2) < 0 ? (side * 2 + 1) : (side * 2);
    int oppLead = comparePods(e, oppBase + 1, oppBase) < 0 ? (oppBase + 1) : oppBase;
    int oppBlk = oppLead ^ 1;
    const PodState &p = e.pods[k];

    bool isBlocker = (k != ownLead) && (e.turn >= 2) && (e.timeout[side] > 28);
    // If ownLead is behind ownSup by <= 0 CPs early on, let both race until turn 4
    if (e.turn < 4) isBlocker = false;

    double tx, ty;
    bool wantShield = false;
    bool wantBoost = false;

    if (!isBlocker) {
        // RUNNER: velocity-compensated drift + pre-turn into CP2 + straight boost + defensive shield
        int cp1 = p.nextCp;
        int cp2 = (cp1 + 1) % e.numCp;
        double dx = e.cpX[cp1] - p.x, dy = e.cpY[cp1] - p.y;
        double dist = sqrt(dx * dx + dy * dy);
        double s3 = 1.0 + 0.85 + 0.7225;
        double c3x = p.x + p.vx * s3 - e.cpX[cp1];
        double c3y = p.y + p.vy * s3 - e.cpY[cp1];
        if (c3x * c3x + c3y * c3y < 520.0 * 520.0 && p.passedCp + 1 < e.totalCp) {
            tx = e.cpX[cp2] - p.vx * 3.0;
            ty = e.cpY[cp2] - p.vy * 3.0;
        } else {
            tx = e.cpX[cp1] - p.vx * 3.0;
            ty = e.cpY[cp1] - p.vy * 3.0;
        }
        // Defensive SHIELD if danger and an enemy is closing fast!
        if (danger[k]) {
            for (int j = 0; j < 2; ++j) {
                const PodState &o = e.pods[oppBase + j];
                double rx = o.x - p.x, ry = o.y - p.y;
                double dvx = o.vx - p.vx, dvy = o.vy - p.vy;
                double d2 = rx * rx + ry * ry;
                double close = -(rx * dvx + ry * dvy);
                if (d2 < 1050.0 * 1050.0 && close > 380.0 * sqrt(d2 + 1.0)) wantShield = true;
            }
        }
        if (p.boostAvail && p.shieldCd == 0 && dist > 4200.0) wantBoost = true;
    } else {
        // BLOCKER / ESCORT: check if oppBlk is actively menacing ownLead's next CP; else hunt oppLead!
        const PodState &ol = e.pods[oppLead];
        const PodState &ob = e.pods[oppBlk];
        const PodState &ml = e.pods[mate];
        double dObToMate = sqrt((ob.x - ml.x) * (ob.x - ml.x) + (ob.y - ml.y) * (ob.y - ml.y));
        double dPtoOb = sqrt((ob.x - p.x) * (ob.x - p.x) + (ob.y - p.y) * (ob.y - p.y));
        bool escortMode = (dObToMate < 2200.0 && dPtoOb < 2600.0);

        const PodState &tgt = escortMode ? ob : ol;
        double dTgt = sqrt((tgt.x - p.x) * (tgt.x - p.x) + (tgt.y - p.y) * (tgt.y - p.y));
        if (!escortMode && dTgt > 3800.0) {
            // Camp oppLead's next checkpoint (or cp+1 if oppLead is about to cross!)
            double dOlCp = sqrt((e.cpX[ol.nextCp] - ol.x) * (e.cpX[ol.nextCp] - ol.x) +
                                (e.cpY[ol.nextCp] - ol.y) * (e.cpY[ol.nextCp] - ol.y));
            int campCp = (dOlCp < 2400.0) ? ((ol.nextCp + 1) % e.numCp) : ol.nextCp;
            tx = e.cpX[campCp] - p.vx * 2.0;
            ty = e.cpY[campCp] - p.vy * 2.0;
        } else {
            // Direct lead-intercept trajectory!
            double leadT = clampD(dTgt / 700.0, 0.5, 4.0);
            tx = tgt.x + tgt.vx * leadT - p.vx * 1.2;
            ty = tgt.y + tgt.vy * leadT - p.vy * 1.2;
        }
        // Offensive HEAVY SHIELD RAM whenever danger & colliding with target enemy!
        if (danger[k]) {
            double rx = tgt.x - p.x, ry = tgt.y - p.y;
            double dvx = tgt.vx - p.vx, dvy = tgt.vy - p.vy;
            double d2 = rx * rx + ry * ry;
            double close = -(rx * dvx + ry * dvy);
            if (d2 < 1100.0 * 1100.0 && close > 220.0 * sqrt(d2 + 1.0)) wantShield = true;
        }
        if (p.boostAvail && p.shieldCd == 0 && dTgt > 2500.0 && dTgt < 6000.0) wantBoost = true;
    }

    double wantAng = exactAtan2(ty - p.y, tx - p.x);
    if (p.angleDeg < 0.0) {
        double baseAng = exactAtan2(e.cpY[p.nextCp] - p.y, e.cpX[p.nextCp] - p.x);
        dAngOut = static_cast<float>(clampD(angleDiff(baseAng, wantAng) / kPi, -1.0, 1.0));
        thrOut = 1.0f;
        modeOut = wantBoost ? 1 : 0;
        return;
    }
    double diff = angleDiff(p.angleRad, wantAng);
    dAngOut = static_cast<float>(clampD(diff / kMaxTurnRad, -1.0, 1.0));
    double absDiff = fabs(diff);
    if (wantShield && danger[k]) {
        modeOut = 2;
        thrOut = 0.0f;
    } else if (wantBoost && absDiff < 0.22) {
        modeOut = 1;
        thrOut = 1.0f;
    } else {
        modeOut = 0;
        if (absDiff > 1.65) thrOut = 0.0f;
        else if (absDiff > 0.85) thrOut = 0.35f;
        else thrOut = 1.0f;
    }
}

} // namespace mpr_gpu_v3
