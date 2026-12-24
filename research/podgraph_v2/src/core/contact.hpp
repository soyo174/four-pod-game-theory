#pragma once
// L1 Contact Screening & Free-Flight Caching (from four-pod-game-theory compiler/03).
// Provides O(1) exact free-flight entry root, quadratic thrust-disk exclusion,
// shield danger checks, and fast collision-free landing cache for batch expansion.
#include "physics.hpp"

namespace mpr {

// Exact necessary & sufficient test for whether two pods can come within 800
// during [0, 1] when allowing an extra relative acceleration disk of radius `margin`.
__attribute__((always_inline)) inline bool mayCollideWithinTurn(const Pod &x, const Pod &y,
                                                                double margin = 0.0) {
    Vec2 d = podPos(x) - podPos(y);
    Vec2 r = podVel(x) - podVel(y);
    double c = normSq(d) - CONTACT_DIST_SQ;
    if (c <= 0.0) return true;
    double a = normSq(r) - margin * margin;
    double b = dot(d, r) - CONTACT_DIST * margin;
    return a + 2.0 * b + c <= 0.0 || (a > 1e-6 && b < 0.0 && -b < a && a * c <= b * b);
}

// Exact free-flight first contact time in [0, remT] after acceleration, or -1 if none.
// Matches referee.go / GameState::simulatePhysics root convention (including touch at remT).
__attribute__((always_inline)) inline double freeFlightContactTime(const Pod &a, const Pod &b,
                                                                   double remT = 1.0) {
    double dx = a.x - b.x, dy = a.y - b.y;
    double C = dx * dx + dy * dy - CONTACT_DIST_SQ;
    if (C <= 0.0) return 0.0;
    double dvx = a.vx - b.vx, dvy = a.vy - b.vy;
    double B = dx * dvx + dy * dvy;
    if (B >= 0.0) return -1.0;
    double A = dvx * dvx + dvy * dvy;
    double disc = B * B - A * C;
    if (disc < 0.0) return -1.0;
    double tHit = (-B - std::sqrt(disc)) / A;
    return tHit <= remT ? tHit : -1.0;
}

__attribute__((always_inline)) inline void computeShieldDanger(const GameState &g,
                                                               bool danger[4]) {
    danger[0] = danger[1] = danger[2] = danger[3] = false;
    for (int i = 0; i < 4; ++i) {
        for (int j = i + 1; j < 4; ++j) {
            if (danger[i] && danger[j]) continue;
            const Pod &a = g.pods[i];
            const Pod &b = g.pods[j];
            bool sameTeam = (i >> 1) == (j >> 1);
            if (!danger[i] &&
                mayCollideWithinTurn(a, b, sameTeam || b.shieldCd ? 0.0 : (b.boostAvail ? 650.0 : 200.0))) {
                danger[i] = true;
            }
            if (!danger[j] &&
                mayCollideWithinTurn(b, a, sameTeam || a.shieldCd ? 0.0 : (a.boostAvail ? 650.0 : 200.0))) {
                danger[j] = true;
            }
        }
    }
}

inline void applyTimeoutShaping(const Track &tr, const GameState &g, float &val) {
    if (std::min(g.timeout[0], g.timeout[1]) < 48) {
        auto dangerScore = [&](int side) -> float {
            int rem = g.timeout[side];
            if (rem >= 48) return 0.0f;
            float bestEta = 1e9f;
            int enemyBase = 2 * (1 - side);
            for (int k = 0; k < 2; ++k) {
                const Pod &p = g.pods[2 * side + k];
                Vec2 cp = tr.cp[p.nextCp];
                Vec2 toCp = cp - podPos(p);
                double lenSq = normSq(toCp);
                float blockPen = 0.0f;
                for (int j = 0; j < 2; ++j) {
                    Vec2 ePos = podPos(g.pods[enemyBase + j]);
                    double dCp = std::sqrt(normSq(cp - ePos));
                    if (dCp < 3000.0) blockPen += 20.0f * static_cast<float>(1.0 - dCp / 3000.0);
                    if (lenSq > 1.0) {
                        double t = clampD(dot(ePos - podPos(p), toCp) / lenSq, 0.0, 1.0);
                        if (t > 0.1 && t < 0.95) {
                            double dSeg = std::sqrt(normSq(ePos - (podPos(p) + toCp * t)));
                            if (dSeg < 1600.0)
                                blockPen += 10.0f * static_cast<float>(1.0 - dSeg / 1600.0);
                        }
                    }
                }
                float eta = static_cast<float>(estimateEta(tr, p)) + blockPen;
                if (eta < bestEta) bestEta = eta;
            }
            float margin = static_cast<float>(rem) - bestEta;
            float risk = 0.0f;
            if (margin < 24.0f) {
                float q = static_cast<float>(clampD((24.0 - margin) / 32.0, 0.0, 1.0));
                risk = 0.45f * q * q;
            }
            return risk;
        };
        float r0 = dangerScore(0), r1 = dangerScore(1);
        if (r0 > 0.0f || r1 > 0.0f) val = (1.0f - r0 - r1 + 2.0f * r0 * r1) * val + (r1 - r0);
    }
    if (std::min(g.timeout[0], g.timeout[1]) <= 15) {
        int dead0 = isTimeoutUnreachable(tr, g, 0) ? 1 : 0;
        int dead1 = isTimeoutUnreachable(tr, g, 1) ? 1 : 0;
        if (dead0 | dead1) {
            const int *t = g.timeout;
            float target = 0.98f * (dead0 != dead1 ? (dead1 - dead0) : ((t[0] > t[1]) - (t[0] < t[1])));
            bool nearAny = false;
            for (int side = 0; side < 2; ++side) {
                if (!(side ? dead1 : dead0)) continue;
                double rad = 900.0 + 850.0 * (t[side] + 1);
                rad *= rad;
                for (int k = 0; k < 2; ++k) {
                    const Pod &p = g.pods[2 * side + k];
                    for (int j = 0; j < 4; ++j) {
                        if (j != 2 * side + k &&
                            (normSq(podPos(g.pods[j]) - podPos(p)) < rad ||
                             mayCollideWithinTurn(g.pods[j], p, 250.0))) {
                            nearAny = true;
                        }
                    }
                }
            }
            val = nearAny ? (0.25f * val + 0.75f * target) : target;
        }
    }
}

// Pre-computed post-acceleration AND collision-free landing state for one pod.
// Enables O(1) assembly for all non-colliding (i, j) pairs in batch expansion.
struct PreparedPod {
    Pod accel;       // State immediately after accelerate()
    Pod landed;      // End-of-turn state assuming zero collisions
    double finishT;  // Finish time in [0, 1] if landed crosses final gate, else 2.0
};

inline PreparedPod preparePod(const Track &tr, const Pod &start, const Move &mv) {
    PreparedPod out{};
    out.accel = start;
    GameState::accelerate(out.accel, mv);
    out.landed = out.accel;
    double x0 = out.accel.x, y0 = out.accel.y;
    out.landed.x = std::floor(x0 + out.accel.vx + 0.5) + 0.0;
    out.landed.y = std::floor(y0 + out.accel.vy + 0.5) + 0.0;
    out.finishT = 2.0;
    if (out.landed.passedCp < tr.totalCp &&
        segmentHitsCheckpoint(x0, y0, out.landed.x, out.landed.y, tr.cpX[out.landed.nextCp],
                              tr.cpY[out.landed.nextCp])) {
        out.finishT = segmentCheckpointTime(x0, y0, out.landed.x, out.landed.y,
                                            tr.cpX[out.landed.nextCp], tr.cpY[out.landed.nextCp]);
        out.landed.passedCp += 1;
        out.landed.nextCp = (out.landed.nextCp + 1) % tr.numCp;
    }
    out.landed.vx = std::trunc(out.accel.vx * 0.85) + 0.0;
    out.landed.vy = std::trunc(out.accel.vy * 0.85) + 0.0;
    return out;
}

// Fast exact step from 4 PreparedPods: if none of the 6 pairs collide in [0, 1],
// skips the collision loop entirely and uses the precomputed landed states in O(1).
inline bool stepFromPrepared(const Track &tr, const GameState &parent,
                             const PreparedPod &p0, const PreparedPod &p1,
                             const PreparedPod &p2, const PreparedPod &p3,
                             GameState &child, int collisionOrderXor = 0) {
    const PreparedPod *pp[4] = {&p0, &p1, &p2, &p3};
    bool anyHit = false;
    for (int i = 0; i < 4 && !anyHit; ++i) {
        for (int j = i + 1; j < 4; ++j) {
            if (freeFlightContactTime(pp[i]->accel, pp[j]->accel, 1.0) >= 0.0) {
                anyHit = true;
                break;
            }
        }
    }
    child = parent;
    if (!anyHit) {
        child.turn += 1;
        double fin[4];
        for (int k = 0; k < 4; ++k) {
            child.pods[k] = pp[k]->landed;
            fin[k] = pp[k]->finishT;
        }
        return child.finalizeTurn(tr, fin, 0);
    }
    for (int k = 0; k < 4; ++k) child.pods[k] = pp[k]->accel;
    return child.simulatePhysics(tr, collisionOrderXor);
}

} // namespace mpr
