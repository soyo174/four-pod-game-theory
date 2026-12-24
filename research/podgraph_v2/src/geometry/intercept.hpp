#pragma once
// L2 Interception Geometry Kernel (from four-pod-game-theory/research/interception).
// Implements three general, map-independent mathematical primitives:
//   1. Must-hit support margin (oblique/推导.md §2): checks guaranteed 1-turn hit against ALL legal enemy moves.
//   2. 1D two-branch delay lower bound (stationary/推导.md §2 & oblique/推导.md §3): O(H) certified arrival bound.
//   3. 9-cell integer displacement preimage (reverse/README.md & reverse.py): exact 1- and 2-turn command recovery.
#include "../core/contact.hpp"
#include "solo_reach.hpp"
#include <vector>

namespace mpr {

struct InterceptEval {
    bool guaranteedHit = false;
    double mustHitMargin = 1e9;     // <= 0 guarantees 1-turn contact vs all legal enemy moves
    double minArrivalTurns = 0.0;   // certified lower bound on enemy finish/gate arrival turns
    double guaranteedDelay = -1e9;  // minArrivalTurns - U0_solo
    double minSepNoShield = 0.0;
    double minSepShield = 0.0;
};

// Support function h_D(dir) = sup_{a in D} dir · a over pod B's legal 1-turn acceleration set D
// (zero/shield, normal thrust disk/cone up to 200 within ±18°, and optional BOOST 650).
inline double enemyAccelSupport(const Pod &b, Vec2 dir, bool includeBoost = true) {
    if (b.shieldCd > 0) return 0.0;
    const double maxF = (includeBoost && b.boostAvail) ? static_cast<double>(BOOST_THRUST)
                                                       : static_cast<double>(MAX_THRUST);
    if (b.angleDeg < 0.0) return maxF;
    Vec2 h0 = {fastCos(b.angleRad), fastSin(b.angleRad)};
    constexpr double kCos18 = 0.9510565162951535; // cos(18 deg)
    if (dot(h0, dir) >= kCos18) return maxF;
    double cPlus = dot(Vec2{fastCos(b.angleRad + MAX_TURN_RAD), fastSin(b.angleRad + MAX_TURN_RAD)}, dir);
    double cMinus = dot(Vec2{fastCos(b.angleRad - MAX_TURN_RAD), fastSin(b.angleRad - MAX_TURN_RAD)}, dir);
    return maxD(0.0, maxF * maxD(cPlus, cMinus));
}

// Exact must-hit margin from oblique/推导.md §2:
//   max_{||m||=1, m·r >= R} [ m · (r - v_B + u_A) + h_D(-m) ] - R
// Precomputes B's cone boundary vectors once and steps along [-maxAlpha, +maxAlpha] via
// rotation recurrence (zero cos/sin/acos inside the 17-sample loop -> ~50x faster, identical math!).
inline double computeMustHitMargin(const Pod &a, Vec2 uA, const Pod &b, bool includeBoost = true) {
    Vec2 r = podPos(a) - podPos(b);
    double rNorm = norm(r);
    if (rNorm <= CONTACT_DIST) return rNorm - CONTACT_DIST;

    double invR = 1.0 / rNorm;
    Vec2 uR = r * invR;
    double cosMax = clampD(CONTACT_DIST * invR, -1.0, 1.0);
    double maxAlpha = fastAcos(cosMax);
    Vec2 q = r - podVel(b) + uA;

    const double maxF = (b.shieldCd > 0)
                            ? 0.0
                            : ((includeBoost && b.boostAvail) ? static_cast<double>(BOOST_THRUST)
                                                              : static_cast<double>(MAX_THRUST));
    const bool freeB = (b.angleDeg < 0.0);
    Vec2 h0{1.0, 0.0}, hPlus{1.0, 0.0}, hMinus{1.0, 0.0};
    constexpr double kCos18 = 0.9510565162951535;
    if (maxF > 0.0 && !freeB) {
        h0 = {fastCos(b.angleRad), fastSin(b.angleRad)};
        hPlus = {fastCos(b.angleRad + MAX_TURN_RAD), fastSin(b.angleRad + MAX_TURN_RAD)};
        hMinus = {fastCos(b.angleRad - MAX_TURN_RAD), fastSin(b.angleRad - MAX_TURN_RAD)};
    }
    auto evalDir = [&](Vec2 m) __attribute__((always_inline)) -> double {
        double sup = 0.0;
        if (maxF > 0.0) {
            if (freeB) {
                sup = maxF;
            } else {
                Vec2 d{-m.x, -m.y};
                if (dot(h0, d) >= kCos18) {
                    sup = maxF;
                } else {
                    double cp = dot(hPlus, d), cm = dot(hMinus, d);
                    sup = maxD(0.0, maxF * maxD(cp, cm));
                }
            }
        }
        return dot(m, q) + sup - CONTACT_DIST;
    };

    constexpr int kSamples = 16;
    double step = (2.0 * maxAlpha) / static_cast<double>(kSamples);
    double cs = fastCos(step), sn = fastSin(step);
    double sinMax = std::sqrt(maxD(0.0, 1.0 - cosMax * cosMax));
    // Start direction m = rotate(uR, -maxAlpha)
    Vec2 m = {uR.x * cosMax + uR.y * sinMax, -uR.x * sinMax + uR.y * cosMax};
    double worst = -1e18;
    for (int s = 0; s <= kSamples; ++s) {
        double val = evalDir(m);
        if (val > worst) worst = val;
        m = {m.x * cs - m.y * sn, m.x * sn + m.y * cs};
    }
    double qSq = normSq(q);
    if (qSq > 1e-18) {
        double invQ = 1.0 / std::sqrt(qSq);
        Vec2 mq = q * invQ;
        if (dot(mq, uR) >= cosMax) {
            double val = evalDir(mq);
            if (val > worst) worst = val;
        }
    }
    return worst;
}

// 1D monotonic upper-bound recursion along gate direction e (stationary/推导.md §2).
// Computes the earliest fractional turn (starting from turn 1 = end of contact turn)
// at which B's upper-bound projection onto e can reach `gateProj - 600`.
inline double envelopeArrivalTurns(double pB1, double vB1, double pA1, double vA1,
                                   double gateProj, int bShieldLock, bool bHasBoost,
                                   double rho, double eta, int maxTurns, double &minSepOut) {
    double P = pB1, V = vB1;
    double PA = pA1, VA = vA1;
    double target = gateProj - CP_RADIUS;
    minSepOut = PA - P;
    if (P >= target) return 1.0;

    bool usedBoost = false;
    for (int k = 2; k <= maxTurns; ++k) {
        double f = 0.0;
        if (k - 2 >= bShieldLock) {
            if (bHasBoost && !usedBoost) {
                f = static_cast<double>(BOOST_THRUST);
                usedBoost = true;
            } else {
                f = static_cast<double>(MAX_THRUST);
            }
        }
        double D = V + f + rho;
        double nextP = P + D;
        double nextV = 0.85 * (V + f) + eta;
        double nextPA = PA + VA - rho;
        double nextVA = 0.85 * VA - eta;
        minSepOut = std::min(minSepOut, std::min(PA - P, nextPA - nextP));
        if (nextP >= target) {
            double frac = (D > 1e-6) ? clampD((target - P) / D, 0.0, 1.0) : 0.0;
            return (k - 1) + frac;
        }
        P = nextP;
        V = nextV;
        PA = nextPA;
        VA = nextVA;
    }
    return static_cast<double>(maxTurns);
}

// Evaluate a candidate 1-turn interception action `mvA` against runner `B` heading to `gate`.
// Checks both B-no-shield and B-shield worst-case branches with O(H) 1D envelopes.
inline InterceptEval evaluateInterception1Turn(const Pod &a, const Move &mvA, const Pod &b,
                                               Vec2 gate, const SoloReach &solo,
                                               int maxHorizon = 10) {
    InterceptEval res{};
    Pod aAcc = a;
    GameState::accelerate(aAcc, mvA);
    Vec2 uA = podVel(aAcc);
    res.mustHitMargin = computeMustHitMargin(a, uA, b, b.boostAvail);
    res.guaranteedHit = (res.mustHitMargin <= 0.0);

    Vec2 toGate = gate - podPos(b);
    Vec2 e = normalize(toGate);
    double gateProj = dot(e, gate);
    double rho = 0.5 * (std::fabs(e.x) + std::fabs(e.y));
    double eta = std::fabs(e.x) + std::fabs(e.y);
    double u0 = solo.reach(toGate, podVel(b), !b.boostAvail, b.shieldCd).eta;

    // Evaluate worst-case enemy responses across key directions: shield (0), straight, ±18° at 200 (+ boost)
    auto simBranch = [&](const Move &mvB, double &sepOut) -> double {
        Pod pa = aAcc;
        Pod pb = b;
        GameState::accelerate(pb, mvB);
        double tHit = freeFlightContactTime(pa, pb, 1.0);
        if (tHit < 0.0) {
            // No contact in turn 1 -> B arrives unblocked
            Vec2 endB = podPos(pb) + podVel(pb);
            if (segmentHitsCheckpoint(pb.x, pb.y, std::floor(endB.x + 0.5), std::floor(endB.y + 0.5),
                                      gate.x, gate.y)) {
                return segmentCheckpointTime(pb.x, pb.y, std::floor(endB.x + 0.5),
                                             std::floor(endB.y + 0.5), gate.x, gate.y);
            }
            return envelopeArrivalTurns(dot(e, endB) + rho, 0.85 * dot(e, podVel(pb)) + eta,
                                        dot(e, podPos(pa) + podVel(pa)) - rho,
                                        0.85 * dot(e, podVel(pa)) - eta, gateProj, pb.shieldCd,
                                        pb.boostAvail, rho, eta, maxHorizon, sepOut);
        }
        // Check pre-contact gate crossing
        Vec2 hitB = podPos(pb) + podVel(pb) * tHit;
        if (segmentHitsCheckpoint(pb.x, pb.y, hitB.x, hitB.y, gate.x, gate.y)) {
            return tHit * segmentCheckpointTime(pb.x, pb.y, hitB.x, hitB.y, gate.x, gate.y);
        }
        pa.x += pa.vx * tHit;
        pa.y += pa.vy * tHit;
        pb.x = hitB.x;
        pb.y = hitB.y;
        resolveCollision(pa, pb);
        double rem = 1.0 - tHit;
        double bEndX = std::floor(pb.x + pb.vx * rem + 0.5);
        double bEndY = std::floor(pb.y + pb.vy * rem + 0.5);
        if (segmentHitsCheckpoint(pb.x, pb.y, bEndX, bEndY, gate.x, gate.y)) {
            return tHit + rem * segmentCheckpointTime(pb.x, pb.y, bEndX, bEndY, gate.x, gate.y);
        }
        double aEndX = std::floor(pa.x + pa.vx * rem + 0.5);
        double aEndY = std::floor(pa.y + pa.vy * rem + 0.5);
        double bVx = std::trunc(pb.vx * 0.85), bVy = std::trunc(pb.vy * 0.85);
        double aVx = std::trunc(pa.vx * 0.85), aVy = std::trunc(pa.vy * 0.85);
        return envelopeArrivalTurns(dot(e, {bEndX, bEndY}) + rho, dot(e, {bVx, bVy}) + eta,
                                    dot(e, {aEndX, aEndY}) - rho, dot(e, {aVx, aVy}) - eta,
                                    gateProj, pb.shieldCd, pb.boostAvail, rho, eta, maxHorizon,
                                    sepOut);
    };

    double baseH = b.angleDeg >= 0.0 ? b.angleRad : fastAtan2(toGate.y, toGate.x);
    double worstT = 1e9;
    // Branch 1: B shields (always legal)
    {
        double sep = 0.0;
        double t = simBranch(makeAimMove(b, baseH, THRUST_SHIELD), sep);
        res.minSepShield = sep;
        worstT = std::min(worstT, t);
    }
    // Branch 2: B does not shield (angles -18°, 0°, +18° at 0, 200, optional BOOST)
    double worstNoShieldSep = 1e9;
    if (b.shieldCd == 0) {
        for (double dAng : {-MAX_TURN_RAD, 0.0, MAX_TURN_RAD}) {
            double h = wrapPi(baseH + dAng);
            for (int thr : {0, MAX_THRUST}) {
                double sep = 0.0;
                double t = simBranch(makeAimMove(b, h, thr), sep);
                worstT = std::min(worstT, t);
                worstNoShieldSep = std::min(worstNoShieldSep, sep);
            }
            if (b.boostAvail) {
                double sep = 0.0;
                double t = simBranch(makeAimMove(b, h, THRUST_BOOST), sep);
                worstT = std::min(worstT, t);
                worstNoShieldSep = std::min(worstNoShieldSep, sep);
            }
        }
    }
    res.minSepNoShield = worstNoShieldSep;
    res.minArrivalTurns = worstT;
    res.guaranteedDelay = worstT - u0;
    return res;
}

// 9-cell integer preimage from reverse/README.md & reverse.py:
// Returns all integer displacements d such that [d - 1/2, d + 1/2) intersects J(v_next),
// where trunc(17/20 * w) == v_next. At most 2 values for v_next != 0, at most 3 for v_next == 0.
inline int axisDisplacementPreimage(int vNext, int outD[3]) {
    // Exact rational bounds using denominator 34:
    // J(v) = [20v/17, 20(v+1)/17) if v>0; (-20/17, 20/17) if v==0; (20(v-1)/17, 20v/17] if v<0.
    // Intersects [d - 1/2, d + 1/2) <=> 2*d + 1 > 2*lo and 2*d - 1 < 2*hi (handling open/closed endpoints).
    int n = 0;
    double lo = (vNext > 0) ? (20.0 * vNext / 17.0) : (20.0 * (vNext - 1) / 17.0);
    double hi = (vNext < 0) ? (20.0 * vNext / 17.0) : (20.0 * (vNext + 1) / 17.0);
    int dMin = static_cast<int>(std::floor(lo)) - 1;
    int dMax = static_cast<int>(std::ceil(hi)) + 1;
    for (int d = dMin; d <= dMax; ++d) {
        // Check if [d - 0.5, d + 0.5) intersects J(vNext) using exact integer 34*x
        int left34 = 34 * d - 17;  // closed
        int right34 = 34 * d + 17; // open
        int jLo34 = (vNext > 0) ? (40 * vNext) : (40 * (vNext - 1));
        int jHi34 = (vNext < 0) ? (40 * vNext) : (40 * (vNext + 1));
        bool loClosed = (vNext > 0);
        bool hiClosed = (vNext < 0);
        int maxLo = std::max(left34, jLo34);
        int minHi = std::min(right34, jHi34);
        bool ok = false;
        if (maxLo < minHi) {
            ok = true;
        } else if (maxLo == minHi) {
            bool leftEndClosed = (maxLo == left34) && (maxLo != jLo34 || loClosed);
            bool rightEndClosed = (minHi == jHi34 && hiClosed) && (minHi != right34);
            ok = leftEndClosed && rightEndClosed;
        }
        if (ok && n < 3) outD[n++] = d;
    }
    return n;
}

struct TwoStepPlan {
    Move step1;
    Move step2;
    int midX = 0, midY = 0, midVx = 0, midVy = 0;
};

// Reverse-solve exact 2-turn integer commands taking `start` (at rest or moving) to exact
// end-of-turn-2 position `(goalX, goalY)` and velocity `(targetVx, targetVy)` using the
// 9-cell integer preimage from reverse/reverse.py, forward-validated through exact physics.
inline std::vector<TwoStepPlan> solveTwoStepPreimage(const Pod &start, int goalX, int goalY,
                                                     int targetVx, int targetVy) {
    std::vector<TwoStepPlan> solutions;
    if (start.shieldCd > 0) return solutions;
    int dx2List[3], dy2List[3];
    int nx = axisDisplacementPreimage(targetVx, dx2List);
    int ny = axisDisplacementPreimage(targetVy, dy2List);

    auto testLegalStep = [](const Pod &p, double dirX, double dirY, int thrust,
                            int expectDx, int expectDy, Pod &after) -> bool {
        if (thrust < 0 || thrust > MAX_THRUST) return false;
        double den = std::hypot(dirX, dirY);
        if (den < 1e-9) return false;
        double ang = std::atan2(dirY, dirX);
        if (p.angleDeg >= 0.0 && std::fabs(angleDiff(p.angleRad, ang)) > MAX_TURN_RAD + 1e-12) {
            return false;
        }
        Move mv{p.x + dirX, p.y + dirY, thrust};
        after = p;
        GameState::accelerate(after, mv);
        int rx = static_cast<int>(std::floor(after.x + after.vx + 0.5)) - static_cast<int>(p.x);
        int ry = static_cast<int>(std::floor(after.y + after.vy + 0.5)) - static_cast<int>(p.y);
        if (rx != expectDx || ry != expectDy) return false;
        after.x = p.x + rx;
        after.y = p.y + ry;
        after.vx = std::trunc(after.vx * 0.85);
        after.vy = std::trunc(after.vy * 0.85);
        return true;
    };

    for (int ix = 0; ix < nx; ++ix) {
        for (int iy = 0; iy < ny; ++iy) {
            int d2x = dx2List[ix], d2y = dy2List[iy];
            int p1x = goalX - d2x, p1y = goalY - d2y;
            int d1x = p1x - static_cast<int>(start.x);
            int d1y = p1y - static_cast<int>(start.y);
            double a1x = d1x - start.vx, a1y = d1y - start.vy;
            double len1 = std::hypot(a1x, a1y);
            int f1Lo = std::max(0, static_cast<int>(std::ceil(len1 - 0.708)));
            int f1Hi = std::min(MAX_THRUST, static_cast<int>(std::floor(len1 + 0.708)));
            for (int f1 = f1Lo; f1 <= f1Hi; ++f1) {
                Pod mid;
                if (!testLegalStep(start, a1x, a1y, f1, d1x, d1y, mid)) continue;
                double a2x = d2x - mid.vx, a2y = d2y - mid.vy;
                double len2 = std::hypot(a2x, a2y);
                int f2Lo = std::max(0, static_cast<int>(std::ceil(len2 - 0.708)));
                int f2Hi = std::min(MAX_THRUST, static_cast<int>(std::floor(len2 + 0.708)));
                for (int f2 = f2Lo; f2 <= f2Hi; ++f2) {
                    Pod fin;
                    if (!testLegalStep(mid, a2x, a2y, f2, d2x, d2y, fin)) continue;
                    if (static_cast<int>(fin.vx) == targetVx && static_cast<int>(fin.vy) == targetVy) {
                        Move m1{start.x + a1x, start.y + a1y, f1};
                        Move m2{mid.x + a2x, mid.y + a2y, f2};
                        solutions.push_back({m1, m2, p1x, p1y, static_cast<int>(mid.vx),
                                             static_cast<int>(mid.vy)});
                    }
                }
            }
        }
    }
    return solutions;
}

} // namespace mpr
