#pragma once
// Bit-exact GPU/CPU Four-Pod Continuous-Control Physics & Relational Feature Extractor.
// Aligned 1:1 with F:/MPR/src/core/physics.hpp and local/referee/referee.go.
// 1 CUDA thread = 1 full 4-pod game (zero Sim-to-Real drift, ~100,000+ games/hr per GPU).

#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define MPR_HD __host__ __device__ __forceinline__
#else
#define MPR_HD inline
#endif

namespace mpr_gpu {

constexpr int kMaxCp = 8;
constexpr int kMaxTurns = 500;
constexpr int kMaxColIters = 100;
constexpr double kPodRadius = 400.0;
constexpr double kContactDist = 800.0;
constexpr double kContactDistSq = 640000.0;
constexpr double kCpRadius = 600.0;
constexpr double kCpRadiusSq = 360000.0;
constexpr double kPi = 3.141592653589793;
constexpr double kTwoPi = 2.0 * kPi;
constexpr double kDegToRad = kPi / 180.0;
constexpr double kMaxTurnRad = 18.0 * kDegToRad;

// Continuous feature dimensions (perspective-normalized per team)
constexpr int kPodFeatDim = 36;
constexpr int kPairFeatDim = 16;
constexpr int kNumPairs = 6; // (0,1), (0,2), (0,3), (1,2), (1,3), (2,3)

struct PodState {
    double x, y, vx, vy;
    double angleDeg, angleRad;
    int32_t nextCp, passedCp, shieldCd;
    int32_t shielded, boostAvail;
};

struct EnvState {
    PodState pods[4];
    double cpX[kMaxCp];
    double cpY[kMaxCp];
    double segDirX[kMaxCp];
    double segDirY[kMaxCp];
    double segLen[kMaxCp];
    double turnSharp[kMaxCp];
    int32_t laps, numCp, totalCp;
    int32_t timeout[2];
    int32_t teamPassed[2];
    int32_t turn;
    int32_t collisions;
    int32_t winner;   // -1 ongoing, 0 team0, 1 team1, 2 draw
    int32_t terminal; // 0 or 1
    uint64_t rng;
};

// Fast xorshift64* PRNG (device-safe)
MPR_HD uint64_t rngNext(uint64_t &s) {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return s * 2685821657736338717ULL;
}

MPR_HD double rngUniform(uint64_t &s) {
    return static_cast<double>(rngNext(s) >> 11) * (1.0 / 9007199254740992.0);
}

MPR_HD double clampD(double v, double lo, double hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

MPR_HD double angleDiff(double from, double to) {
    double d = fmod(to - from, kTwoPi);
    return fmod(2.0 * d, kTwoPi) - d;
}

MPR_HD double radToDeg360(double rad) {
    return fmod(fmod(rad, kTwoPi) + kTwoPi, kTwoPi) * (180.0 / kPi);
}

MPR_HD double exactAtan2(double y, double x) {
    if (y == 0.0) {
        return (copysign(1.0, x) == 1.0) ? copysign(0.0, y) : copysign(kPi, y);
    }
    return atan2(y, x);
}

MPR_HD void precomputeTrack(EnvState &e) {
    e.totalCp = e.laps * e.numCp;
    for (int i = 0; i < e.numCp; ++i) {
        int nxt = (i + 1) % e.numCp;
        double dx = e.cpX[nxt] - e.cpX[i];
        double dy = e.cpY[nxt] - e.cpY[i];
        double l = sqrt(dx * dx + dy * dy);
        e.segLen[i] = l;
        if (l > 1e-9) {
            e.segDirX[i] = dx / l;
            e.segDirY[i] = dy / l;
        } else {
            e.segDirX[i] = 1.0;
            e.segDirY[i] = 0.0;
        }
    }
    for (int i = 0; i < e.numCp; ++i) {
        int prv = (i + e.numCp - 1) % e.numCp;
        double dp = e.segDirX[prv] * e.segDirX[i] + e.segDirY[prv] * e.segDirY[i];
        e.turnSharp[i] = 0.5 * (1.0 - dp);
    }
}

MPR_HD void resetEnv(EnvState &e, double prestepProb) {
    e.laps = 3;
    e.numCp = 3 + static_cast<int32_t>(rngNext(e.rng) % 4ULL); // 3..6 checkpoints
    for (int i = 0; i < e.numCp; ++i) {
        for (int tries = 0; tries < 200; ++tries) {
            double x = floor(1200.0 + rngUniform(e.rng) * 13600.0);
            double y = floor(1200.0 + rngUniform(e.rng) * 6600.0);
            bool ok = true;
            for (int j = 0; j < i; ++j) {
                double dx = x - e.cpX[j], dy = y - e.cpY[j];
                if (dx * dx + dy * dy < 2400.0 * 2400.0) {
                    ok = false;
                    break;
                }
            }
            if (ok || tries == 199) {
                e.cpX[i] = x;
                e.cpY[i] = y;
                break;
            }
        }
    }
    precomputeTrack(e);

    double dx = e.cpX[1] - e.cpX[0], dy = e.cpY[1] - e.cpY[0];
    double d = sqrt(dx * dx + dy * dy);
    double dirX = d > 1e-9 ? dx / d : 1.0;
    double dirY = d > 1e-9 ? dy / d : 0.0;
    double perpX = -dirY, perpY = dirX;
    const double offsets[4] = {-1500.0, 500.0, -500.0, 1500.0};

    e.turn = 0;
    e.timeout[0] = 100;
    e.timeout[1] = 100;
    e.teamPassed[0] = 0;
    e.teamPassed[1] = 0;
    e.collisions = 0;
    e.winner = -1;
    e.terminal = 0;

    // Optional Turn-0 random heading curriculum (like "35% Turn-0 pre-step")
    bool prestep = (prestepProb > 0.0 && rngUniform(e.rng) < prestepProb);
    double baseAng = exactAtan2(dirY, dirX);
    for (int k = 0; k < 4; ++k) {
        PodState &p = e.pods[k];
        p.x = floor(e.cpX[0] + perpX * offsets[k] + 0.5);
        p.y = floor(e.cpY[0] + perpY * offsets[k] + 0.5);
        p.vx = 0.0;
        p.vy = 0.0;
        if (prestep) {
            double jitter = (rngUniform(e.rng) * 2.0 - 1.0) * 0.45;
            p.angleRad = baseAng + jitter;
            p.angleDeg = radToDeg360(p.angleRad);
        } else {
            p.angleDeg = -1.0;
            p.angleRad = 0.0;
        }
        p.nextCp = 1;
        p.passedCp = 0;
        p.shieldCd = 0;
        p.shielded = 0;
        p.boostAvail = 1;
    }
}

MPR_HD bool segHitsCp(double x0, double y0, double x1, double y1, double cx, double cy) {
    double dx = x1 - x0, dy = y1 - y0;
    double rx = cx - x0, ry = cy - y0;
    double lenSq = dx * dx + dy * dy;
    double along = rx * dx + ry * dy;
    if (along <= 0.0) return rx * rx + ry * ry < kCpRadiusSq;
    if (along >= lenSq) {
        double ex = cx - x1, ey = cy - y1;
        double distSq = ex * ex + ey * ey;
        return distSq < kCpRadiusSq || (distSq == kCpRadiusSq && along > lenSq);
    }
    double cr = rx * dy - ry * dx;
    return cr * cr < kCpRadiusSq * lenSq;
}

MPR_HD double segCpTime(double x0, double y0, double x1, double y1, double cx, double cy) {
    double rx = x0 - cx, ry = y0 - cy;
    double c = rx * rx + ry * ry - kCpRadiusSq;
    if (c <= 0.0) return 0.0;
    double dx = x1 - x0, dy = y1 - y0;
    double a = dx * dx + dy * dy;
    if (a <= 0.0) return 0.0;
    double b = rx * dx + ry * dy;
    double disc = b * b - a * c;
    if (disc < 0.0) disc = 0.0;
    double s = c / (-b + sqrt(disc));
    return clampD(s, 0.0, 1.0);
}

MPR_HD void resolveCollision(PodState &a, PodState &b) {
    double invA = a.shielded ? 0.1 : 1.0;
    double invB = b.shielded ? 0.1 : 1.0;
    double dx = b.x - a.x, dy = b.y - a.y;
    double dist = sqrt(dx * dx + dy * dy);
    if (dist == 0.0) {
        dx = 1.0;
        dy = 0.0;
    } else {
        dx /= dist;
        dy /= dist;
    }
    double impulse = (dx * (a.vx - b.vx) + dy * (a.vy - b.vy)) / (invA + invB);
    impulse = impulse < 120.0 ? impulse + 120.0 : impulse + impulse;
    double fx = dx * -impulse, fy = dy * -impulse;
    a.vx += fx * invA;
    a.vy += fy * invA;
    b.vx -= fx * invB;
    b.vy -= fy * invB;
    if (dist <= kContactDist) {
        double sep = -(dist - kContactDist) * 0.5 + 1e-5;
        a.x += dx * -sep;
        a.y += dy * -sep;
        b.x += dx * sep;
        b.y += dy * sep;
    }
}

MPR_HD void checkCp(EnvState &e, int k, double x0, double y0, double x1, double y1,
                    double t0, double t1, double finishTime[4]) {
    PodState &p = e.pods[k];
    if (p.passedCp < e.totalCp && segHitsCp(x0, y0, x1, y1, e.cpX[p.nextCp], e.cpY[p.nextCp])) {
        finishTime[k] = t0 + segCpTime(x0, y0, x1, y1, e.cpX[p.nextCp], e.cpY[p.nextCp]) * (t1 - t0);
        p.passedCp += 1;
        p.nextCp = (p.nextCp + 1) % e.numCp;
    }
}

MPR_HD int comparePods(const EnvState &e, int i, int j) {
    const PodState &a = e.pods[i], &b = e.pods[j];
    if (a.passedCp != b.passedCp) return a.passedCp > b.passedCp ? -1 : 1;
    double ax = a.x - e.cpX[a.nextCp], ay = a.y - e.cpY[a.nextCp];
    double bx = b.x - e.cpX[b.nextCp], by = b.y - e.cpY[b.nextCp];
    double da = ax * ax + ay * ay, db = bx * bx + by * by;
    return da < db ? -1 : (da > db ? 1 : 0);
}

// Convert continuous action (dAng in [-1, 1], thrustNorm in [0, 1], mode in {0:thrust, 1:boost, 2:shield})
// into exact CodinGame target (tx, ty) and thrust int (-1 shield, -2 boost, 0..200)
MPR_HD void decodeContinuousCmd(const EnvState &e, int k, float dAng, float thrustNorm, int mode,
                                double &tx, double &ty, int &thrustOut) {
    const PodState &p = e.pods[k];
    double da = clampD(static_cast<double>(dAng), -1.0, 1.0);
    double heading;
    if (p.angleDeg < 0.0) {
        double base = exactAtan2(e.cpY[p.nextCp] - p.y, e.cpX[p.nextCp] - p.x);
        heading = base + da * kPi;
    } else {
        heading = p.angleRad + da * kMaxTurnRad;
    }
    tx = floor(p.x + cos(heading) * 1e5 + 0.5);
    ty = floor(p.y + sin(heading) * 1e5 + 0.5);
    if (mode == 2) {
        thrustOut = -1; // SHIELD
    } else if (mode == 1) {
        thrustOut = -2; // BOOST
    } else {
        double tn = clampD(static_cast<double>(thrustNorm), 0.0, 1.0);
        thrustOut = static_cast<int>(floor(tn * 200.0 + 0.5));
    }
}

MPR_HD void acceleratePod(PodState &p, double targetX, double targetY, int req) {
    p.shielded = 0;
    int effThrust;
    if (req == -1) {
        p.shielded = 1;
        p.shieldCd = 3;
        effThrust = 0;
    } else if (p.shieldCd > 0) {
        p.shieldCd -= 1;
        effThrust = 0;
        if (req == -2) p.boostAvail = 0;
    } else if (req == -2) {
        effThrust = p.boostAvail ? 650 : 200;
        p.boostAvail = 0;
    } else {
        effThrust = req < 200 ? (req > 0 ? req : 0) : 200;
    }
    if (targetX == p.x && targetY == p.y) return;
    double heading = exactAtan2(targetY - p.y, targetX - p.x);
    if (p.angleDeg >= 0.0) {
        double diff = angleDiff(p.angleRad, heading);
        if (diff < -kMaxTurnRad) heading = p.angleRad - kMaxTurnRad;
        else if (diff > kMaxTurnRad) heading = p.angleRad + kMaxTurnRad;
    }
    p.angleRad = heading;
    p.angleDeg = radToDeg360(heading);
    p.vx += cos(heading) * effThrust;
    p.vy += sin(heading) * effThrust;
}

// Exact step from decoded (tx[4], ty[4], thrust[4]), bit-exact with physics.hpp::applyMoves()
MPR_HD bool stepExact(EnvState &e, const double tx[4], const double ty[4], const int thrust[4]) {
    if (e.terminal) return true;
    for (int k = 0; k < 4; ++k) acceleratePod(e.pods[k], tx[k], ty[k], thrust[k]);

    e.turn += 1;
    double prevX[4], prevY[4], prevT[4] = {0.0, 0.0, 0.0, 0.0};
    double finishTime[4] = {2.0, 2.0, 2.0, 2.0};
    for (int k = 0; k < 4; ++k) {
        prevX[k] = e.pods[k].x;
        prevY[k] = e.pods[k].y;
    }
    double remT = 1.0;
    int colCount = 0;
    while (remT > 0.0 && colCount < kMaxColIters) {
        double bestT = remT;
        int colA = -1, colB = -1;
        for (int hi = 3; hi > 0; --hi) {
            for (int lo = hi - 1; lo >= 0; --lo) {
                const PodState &a = e.pods[hi];
                const PodState &b = e.pods[lo];
                double dx = a.x - b.x, dy = a.y - b.y;
                double dvx = a.vx - b.vx, dvy = a.vy - b.vy;
                double C = dx * dx + dy * dy - kContactDistSq;
                double tHit;
                if (C <= 0.0) {
                    tHit = 0.0;
                } else {
                    double B = dx * dvx + dy * dvy;
                    if (B >= 0.0) continue;
                    double A = dvx * dvx + dvy * dvy;
                    double disc = B * B - A * C;
                    if (disc < 0.0) continue;
                    tHit = (-B - sqrt(disc)) / A;
                }
                if (tHit <= bestT) {
                    bestT = tHit;
                    colA = hi;
                    colB = lo;
                }
            }
        }
        if (colA < 0) break;
        for (int k = 0; k < 4; ++k) {
            e.pods[k].x += e.pods[k].vx * bestT;
            e.pods[k].y += e.pods[k].vy * bestT;
        }
        remT -= bestT;
        colCount++;
        resolveCollision(e.pods[colA], e.pods[colB]);
        if (remT > 0.0) {
            for (int k = 0; k < 4; ++k) {
                checkCp(e, k, prevX[k], prevY[k], e.pods[k].x, e.pods[k].y, prevT[k], 1.0 - remT,
                        finishTime);
                prevX[k] = e.pods[k].x;
                prevY[k] = e.pods[k].y;
                prevT[k] = 1.0 - remT;
            }
        }
    }
    for (int k = 0; k < 4; ++k) {
        PodState &p = e.pods[k];
        p.x = floor(p.x + p.vx * remT + 0.5) + 0.0;
        p.y = floor(p.y + p.vy * remT + 0.5) + 0.0;
        checkCp(e, k, prevX[k], prevY[k], p.x, p.y, prevT[k], 1.0, finishTime);
        p.vx = trunc(p.vx * 0.85) + 0.0;
        p.vy = trunc(p.vy * 0.85) + 0.0;
    }

    e.collisions = colCount;
    e.timeout[0] -= 1;
    e.timeout[1] -= 1;
    bool t0Done = e.pods[0].passedCp >= e.totalCp || e.pods[1].passedCp >= e.totalCp;
    bool t1Done = e.pods[2].passedCp >= e.totalCp || e.pods[3].passedCp >= e.totalCp;
    if (t0Done || t1Done) {
        e.terminal = 1;
        if (!(t0Done && t1Done)) {
            e.winner = t1Done ? 1 : 0;
            return true;
        }
        double ft0 = 2.0, ft1 = 2.0;
        for (int k = 0; k < 2; ++k) {
            if (e.pods[k].passedCp >= e.totalCp && finishTime[k] < ft0) ft0 = finishTime[k];
            if (e.pods[2 + k].passedCp >= e.totalCp && finishTime[2 + k] < ft1) ft1 = finishTime[2 + k];
        }
        e.winner = (ft0 < ft1) ? 0 : (ft1 < ft0 ? 1 : 2);
        return true;
    }
    for (int s = 0; s < 2; ++s) {
        int sum = e.pods[2 * s].passedCp + e.pods[2 * s + 1].passedCp;
        if (sum > e.teamPassed[s]) {
            e.teamPassed[s] = sum;
            e.timeout[s] = 100;
        }
    }
    if (e.timeout[0] < 0 || e.timeout[1] < 0) {
        e.terminal = 1;
        e.winner = (e.timeout[0] < 0 && e.timeout[1] < 0) ? 2 : (e.timeout[0] < 0 ? 1 : 0);
        return true;
    }
    if (e.turn >= kMaxTurns) {
        e.terminal = 1;
        int best0 = comparePods(e, 1, 0) < 0 ? 1 : 0;
        int best1 = comparePods(e, 3, 2) < 0 ? 3 : 2;
        int c = comparePods(e, best1, best0);
        e.winner = c < 0 ? 1 : (c > 0 ? 0 : 2);
        return true;
    }
    return false;
}

// Smooth zero-sum team progress potential Phi(s) in [-1, 1] for Nash-preserving PBRS
MPR_HD float computeTeamPotential(const EnvState &e) {
    auto podProg = [&](int k) -> double {
        const PodState &p = e.pods[k];
        double dx = e.cpX[p.nextCp] - p.x, dy = e.cpY[p.nextCp] - p.y;
        double d = sqrt(dx * dx + dy * dy);
        double seg = e.segLen[(p.nextCp + e.numCp - 1) % e.numCp];
        double frac = 1.0 - clampD(d / (seg > 1000.0 ? seg : 4000.0), 0.0, 1.5);
        return (static_cast<double>(p.passedCp) + 0.5 * frac) / static_cast<double>(e.totalCp);
    };
    double p0 = podProg(0), p1 = podProg(1);
    double p2 = podProg(2), p3 = podProg(3);
    double best0 = p0 > p1 ? p0 : p1;
    double best1 = p2 > p3 ? p2 : p3;
    return static_cast<float>(clampD((best0 - best1) * 2.0, -1.0, 1.0));
}

// Perspective-normalized relational features for `side` (0 or 1):
// local pods 0,1 = own pods; local pods 2,3 = opp pods. Exact team-swap & pod-swap equivariant!
MPR_HD void extractSideFeatures(const EnvState &e, int side, float *podOut, float *pairOut) {
    int mapP[4] = {side ? 2 : 0, side ? 3 : 1, side ? 0 : 2, side ? 1 : 3};
    double fwdX[4], fwdY[4], latX[4], latY[4];

    for (int i = 0; i < 4; ++i) {
        const PodState &p = e.pods[mapP[i]];
        int cp1 = p.nextCp;
        int cp2 = (cp1 + 1) % e.numCp;
        int cp3 = (cp1 + 2) % e.numCp;
        double dx1 = e.cpX[cp1] - p.x, dy1 = e.cpY[cp1] - p.y;
        double d1 = sqrt(dx1 * dx1 + dy1 * dy1);
        double invD1 = d1 > 1.0 ? 1.0 / d1 : 1.0;

        if (p.angleDeg < 0.0) {
            fwdX[i] = dx1 * invD1;
            fwdY[i] = dy1 * invD1;
        } else {
            fwdX[i] = cos(p.angleRad);
            fwdY[i] = sin(p.angleRad);
        }
        latX[i] = -fwdY[i];
        latY[i] = fwdX[i];

        auto rotFwd = [&](double x, double y) -> double { return x * fwdX[i] + y * fwdY[i]; };
        auto rotLat = [&](double x, double y) -> double { return x * latX[i] + y * latY[i]; };

        double dx2 = e.cpX[cp2] - p.x, dy2 = e.cpY[cp2] - p.y;
        double d2 = sqrt(dx2 * dx2 + dy2 * dy2);
        double dx3 = e.cpX[cp3] - p.x, dy3 = e.cpY[cp3] - p.y;
        double d3 = sqrt(dx3 * dx3 + dy3 * dy3);

        double spd = sqrt(p.vx * p.vx + p.vy * p.vy);
        double vFwd = rotFwd(p.vx, p.vy);
        double vLat = rotLat(p.vx, p.vy);
        double vAlongCp = (p.vx * dx1 + p.vy * dy1) * invD1;
        double vPerpCp = (p.vy * dx1 - p.vx * dy1) * invD1;

        // Analytical coast-into-CP indicator (can coast into cp1 within 3 turns with 0.85 drag)
        double s3 = 1.0 + 0.85 + 0.7225;
        double c3x = p.x + p.vx * s3 - e.cpX[cp1];
        double c3y = p.y + p.vy * s3 - e.cpY[cp1];
        double dCoast3 = sqrt(c3x * c3x + c3y * c3y);

        // Next segment direction in pod heading frame
        double seg1Fwd = rotFwd(e.segDirX[cp1], e.segDirY[cp1]);
        double seg1Lat = rotLat(e.segDirX[cp1], e.segDirY[cp1]);
        double seg2Fwd = rotFwd(e.segDirX[cp2], e.segDirY[cp2]);
        double seg2Lat = rotLat(e.segDirX[cp2], e.segDirY[cp2]);

        int teamIdx = (i < 2) ? side : (1 - side);
        int mateLocal = i ^ 1;
        const PodState &mate = e.pods[mapP[mateLocal]];
        double mateAhead = static_cast<double>(p.passedCp - mate.passedCp);

        float *f = podOut + i * kPodFeatDim;
        f[0] = static_cast<float>(clampD(rotFwd(dx1, dy1) / 6000.0, -2.5, 2.5));
        f[1] = static_cast<float>(clampD(rotLat(dx1, dy1) / 6000.0, -2.5, 2.5));
        f[2] = static_cast<float>(clampD(d1 / 8000.0, 0.0, 2.5));
        f[3] = static_cast<float>(clampD(d1 / 1500.0, 0.0, 2.0));
        f[4] = static_cast<float>(rotFwd(dx1 * invD1, dy1 * invD1));
        f[5] = static_cast<float>(rotLat(dx1 * invD1, dy1 * invD1));
        f[6] = static_cast<float>(clampD(rotFwd(dx2, dy2) / 8000.0, -2.5, 2.5));
        f[7] = static_cast<float>(clampD(rotLat(dx2, dy2) / 8000.0, -2.5, 2.5));
        f[8] = static_cast<float>(clampD(d2 / 10000.0, 0.0, 2.5));
        f[9] = static_cast<float>(clampD(rotFwd(dx3, dy3) / 10000.0, -2.5, 2.5));
        f[10] = static_cast<float>(clampD(rotLat(dx3, dy3) / 10000.0, -2.5, 2.5));
        f[11] = static_cast<float>(clampD(d3 / 12000.0, 0.0, 2.5));
        f[12] = static_cast<float>(clampD(vFwd / 1000.0, -2.0, 2.0));
        f[13] = static_cast<float>(clampD(vLat / 1000.0, -2.0, 2.0));
        f[14] = static_cast<float>(clampD(spd / 1000.0, 0.0, 2.0));
        f[15] = static_cast<float>(clampD(vAlongCp / 1000.0, -2.0, 2.0));
        f[16] = static_cast<float>(clampD(vPerpCp / 1000.0, -2.0, 2.0));
        f[17] = static_cast<float>(seg1Fwd);
        f[18] = static_cast<float>(seg1Lat);
        f[19] = static_cast<float>(seg2Fwd);
        f[20] = static_cast<float>(seg2Lat);
        f[21] = static_cast<float>(e.turnSharp[cp1]);
        f[22] = static_cast<float>(e.turnSharp[cp2]);
        f[23] = static_cast<float>(clampD(dCoast3 / 3000.0, 0.0, 2.5));
        f[24] = dCoast3 < 580.0 ? 1.0f : 0.0f;
        f[25] = static_cast<float>(p.passedCp) / static_cast<float>(e.totalCp);
        f[26] = static_cast<float>(e.totalCp - p.passedCp) / 18.0f;
        f[27] = (p.passedCp + 1 == e.totalCp) ? 1.0f : 0.0f;
        f[28] = static_cast<float>(e.timeout[teamIdx]) / 100.0f;
        f[29] = e.timeout[teamIdx] < 25 ? 1.0f : 0.0f;
        f[30] = static_cast<float>(p.shieldCd) / 3.0f;
        f[31] = p.shieldCd > 0 ? 1.0f : 0.0f;
        f[32] = p.boostAvail ? 1.0f : 0.0f;
        f[33] = p.angleDeg < 0.0 ? 1.0f : 0.0f;
        f[34] = static_cast<float>(clampD(mateAhead / 4.0, -1.5, 1.5));
        f[35] = (i < 2) ? 1.0f : -1.0f; // own vs enemy indicator
    }

    // 6 unordered pairs: (0,1), (0,2), (0,3), (1,2), (1,3), (2,3)
    const int pA[6] = {0, 0, 0, 1, 1, 2};
    const int pB[6] = {1, 2, 3, 2, 3, 3};
    for (int eIdx = 0; eIdx < kNumPairs; ++eIdx) {
        int ia = pA[eIdx], ib = pB[eIdx];
        const PodState &a = e.pods[mapP[ia]];
        const PodState &b = e.pods[mapP[ib]];
        double dx = b.x - a.x, dy = b.y - a.y;
        double dvx = b.vx - a.vx, dvy = b.vy - a.vy;
        double distSq = dx * dx + dy * dy;
        double dist = sqrt(distSq);
        double invD = dist > 1.0 ? 1.0 / dist : 1.0;
        double closeSpd = -(dx * dvx + dy * dvy) * invD;

        // Free-flight TTC up to 6 turns
        double ttc = 6.0;
        double C = distSq - kContactDistSq;
        if (C <= 0.0) {
            ttc = 0.0;
        } else {
            double B = dx * dvx + dy * dvy;
            if (B < 0.0) {
                double A = dvx * dvx + dvy * dvy;
                double disc = B * B - A * C;
                if (disc >= 0.0 && A > 1e-6) {
                    double th = (-B - sqrt(disc)) / A;
                    if (th < ttc) ttc = th;
                }
            }
        }
        // Projected relative pos in pod_a frame and pod_b frame
        double relAFwd = dx * fwdX[ia] + dy * fwdY[ia];
        double relALat = dx * latX[ia] + dy * latY[ia];
        double relBFwd = (-dx) * fwdX[ib] + (-dy) * fwdY[ib];
        double relBLat = (-dx) * latX[ib] + (-dy) * latY[ib];
        double rvAFwd = dvx * fwdX[ia] + dvy * fwdY[ia];
        double rvALat = dvx * latX[ia] + dvy * latY[ia];
        double rvBFwd = (-dvx) * fwdX[ib] + (-dvy) * fwdY[ib];
        double rvBLat = (-dvx) * latX[ib] + (-dvy) * latY[ib];

        // Distance from pod_b to pod_a's next CP, and pod_a to pod_b's next CP
        double dBtoAcp = sqrt((b.x - e.cpX[a.nextCp]) * (b.x - e.cpX[a.nextCp]) +
                              (b.y - e.cpY[a.nextCp]) * (b.y - e.cpY[a.nextCp]));
        double dAtoBcp = sqrt((a.x - e.cpX[b.nextCp]) * (a.x - e.cpX[b.nextCp]) +
                              (a.y - e.cpY[b.nextCp]) * (a.y - e.cpY[b.nextCp]));

        float *pf = pairOut + eIdx * kPairFeatDim;
        pf[0] = static_cast<float>(clampD(dist / 6000.0, 0.0, 2.5));
        pf[1] = static_cast<float>(clampD((dist - kContactDist) / 1500.0, -0.5, 2.5));
        pf[2] = static_cast<float>(clampD(closeSpd / 1000.0, -2.0, 2.0));
        pf[3] = static_cast<float>(ttc / 6.0);
        pf[4] = ttc <= 1.0 ? 1.0f : 0.0f;
        pf[5] = static_cast<float>(clampD(relAFwd / 5000.0, -2.5, 2.5));
        pf[6] = static_cast<float>(clampD(relALat / 5000.0, -2.5, 2.5));
        pf[7] = static_cast<float>(clampD(relBFwd / 5000.0, -2.5, 2.5));
        pf[8] = static_cast<float>(clampD(relBLat / 5000.0, -2.5, 2.5));
        pf[9] = static_cast<float>(clampD(rvAFwd / 1000.0, -2.0, 2.0));
        pf[10] = static_cast<float>(clampD(rvALat / 1000.0, -2.0, 2.0));
        pf[11] = static_cast<float>(clampD(rvBFwd / 1000.0, -2.0, 2.0));
        pf[12] = static_cast<float>(clampD(rvBLat / 1000.0, -2.0, 2.0));
        pf[13] = static_cast<float>(clampD(dBtoAcp / 6000.0, 0.0, 2.5));
        pf[14] = static_cast<float>(clampD(dAtoBcp / 6000.0, 0.0, 2.5));
        pf[15] = ((ia < 2) == (ib < 2)) ? 1.0f : -1.0f;
    }
}

} // namespace mpr_gpu
