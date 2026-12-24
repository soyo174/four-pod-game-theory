#pragma once
// L2 Hard Certificates:
//   1. cleanFinish (from v123/finish.hpp, zero globals): 1-turn collision-free win certificate.
//   2. exactGateSurvival1Turn (from four-pod-game-theory compiler/03 eq.(4)): exact integer
//      checkpoint crossing check under 1-turn clock urgency.
#include "../core/belief.hpp"

namespace mpr {

inline double segmentOriginMiss(Vec2 d, Vec2 v) {
    double u = clampD(-dot(d, v) / maxD(1e-8, normSq(v)), 0.0, 1.0);
    return norm(d + v * u);
}

// Conditional 1-turn collision-free finish certificate (pure, takes explicit Context).
inline bool cleanFinish(const Context &ctx, JointMove &out) {
    const GameState &g = ctx.state;
    const Track &tr = ctx.track;
    if (g.turn == 0) return false;
    for (int id = 0; id < 2; ++id) {
        const Pod &p = g.pods[id];
        if (p.passedCp != tr.totalCp - 1 || ctx.podInput[id][4] < 0) continue;
        Vec2 target = tr.cp[p.nextCp];
        Vec2 d = target - podPos(p);
        if (segmentOriginMiss(d, podVel(p) * -1.0) > 1251.0) continue;
        Vec2 v[4];
        double radius[4] = {0.0, 0.0, 650.0, 650.0};
        for (int k = 0; k < 4; ++k) {
            const Pod &q = g.pods[k];
            v[k] = podVel(q);
            if (k >= 2 && q.passedCp + 1 >= tr.totalCp &&
                segmentOriginMiss(podPos(q) - tr.cp[q.nextCp], v[k]) <= 1252.0) {
                return false;
            }
        }
        const Pod &u = g.pods[id ^ 1];
        Vec2 gate = tr.cp[u.nextCp];
        out.move[id ^ 1] = {gate.x, gate.y, 0};
        for (int power : {0, MAX_THRUST, THRUST_BOOST}) {
            if ((power && p.shieldCd) || (power == THRUST_BOOST && !p.boostAvail)) {
                continue;
            }
            Pod q = p;
            setAngleDeg(q, ctx.podInput[id][4]);
            Vec2 a = d - podVel(p);
            double h = q.angleRad +
                       clampD(angleDiff(q.angleRad, fastAtan2(a.y, a.x)), -MAX_TURN_RAD, MAX_TURN_RAD);
            Move m = makeAimMove(q, h, power);
            GameState::accelerate(q, m);
            v[id] = podVel(q);
            radius[id] = (power == THRUST_BOOST) ? 6.0 : (power ? 2.0 : 0.0);
            if (segmentOriginMiss(d, v[id] * -1.0) >= 599.0 - radius[id]) continue;
            bool safe = true;
            for (int i = 0; i < 4; ++i) {
                for (int j = 0; j < i; ++j) {
                    if (segmentOriginMiss(podPos(g.pods[i]) - podPos(g.pods[j]), v[i] - v[j]) <=
                        801.0 + radius[i] + radius[j]) {
                        safe = false;
                    }
                }
            }
            if (safe) {
                out.move[id] = m;
                return true;
            }
        }
    }
    return false;
}

// Exact integer 1-turn checkpoint crossing test (compiler/03-physics.md §4):
// Verifies whether a pod can legally cross its next checkpoint in 1 turn accounting for
// integer endpoint rounding floor(x + vx + 0.5) and returns the minimum-thrust or best-exit move.
inline bool findExactGateCrossing1Turn(const Track &tr, const Pod &p, Move &outMove) {
    Vec2 cp = tr.cp[p.nextCp];
    Vec2 toCp = cp - podPos(p);
    double maxReach = norm(podVel(p)) + (p.shieldCd ? 0.0 : (p.boostAvail ? 650.0 : 200.0)) + CP_RADIUS + 2.0;
    if (norm(toCp) > maxReach) return false;

    double baseH = p.angleDeg >= 0.0 ? p.angleRad : fastAtan2(toCp.y, toCp.x);
    double directAng = fastAtan2(toCp.y - p.vy, toCp.x - p.vx);
    double clampedAng = (p.angleDeg < 0.0)
                            ? directAng
                            : wrapPi(baseH + clampD(angleDiff(baseH, directAng), -MAX_TURN_RAD, MAX_TURN_RAD));

    double candAngles[5] = {
        clampedAng,
        wrapPi(baseH),
        wrapPi(baseH - MAX_TURN_RAD),
        wrapPi(baseH + MAX_TURN_RAD),
        (p.angleDeg < 0.0) ? fastAtan2(toCp.y, toCp.x)
                           : wrapPi(baseH + clampD(angleDiff(baseH, fastAtan2(toCp.y, toCp.x)),
                                                   -MAX_TURN_RAD, MAX_TURN_RAD)),
    };
    int thrusts[4] = {0, 100, MAX_THRUST, THRUST_BOOST};
    for (int tIdx = 0; tIdx < 4; ++tIdx) {
        int thr = thrusts[tIdx];
        if (thr != 0 && p.shieldCd > 0) continue;
        if (thr == THRUST_BOOST && !p.boostAvail) continue;
        for (double ang : candAngles) {
            Move mv = makeAimMove(p, ang, thr);
            Pod q = p;
            GameState::accelerate(q, mv);
            double x1 = std::floor(q.x + q.vx + 0.5);
            double y1 = std::floor(q.y + q.vy + 0.5);
            if (segmentHitsCheckpoint(q.x, q.y, x1, y1, cp.x, cp.y)) {
                outMove = mv;
                return true;
            }
        }
    }
    return false;
}

} // namespace mpr
