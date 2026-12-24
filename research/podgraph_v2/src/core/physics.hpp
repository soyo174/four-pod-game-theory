#pragma once
// L1 Core Physics: Pure, re-entrant, zero-global-state four-pod dynamics aligned
// bit-for-bit with local/referee/referee.go and experiments/v123/core.hpp.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace mpr {

constexpr int MAX_CHECKPOINTS = 8;
constexpr int THRUST_SHIELD = -1;
constexpr int THRUST_BOOST = -2;
constexpr int MAX_THRUST = 200;
constexpr int BOOST_THRUST = 650;
constexpr int MAX_TURNS = 500;
constexpr int RESULT_DRAW = 2;
constexpr int MAX_COLLISION_ITERS = 100;
constexpr double POD_RADIUS = 400.0;
constexpr double CONTACT_DIST = 800.0;
constexpr double CONTACT_DIST_SQ = 640000.0;
constexpr double CP_RADIUS = 600.0;
constexpr double CP_RADIUS_SQ = 360000.0;
constexpr double PI = 3.141592653589793;
constexpr double TWO_PI = 2.0 * PI;
constexpr double DEG_TO_RAD = PI / 180.0;
constexpr double MAX_TURN_RAD = 18.0 * DEG_TO_RAD;

inline uint64_t nowNs() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

inline double elapsedMs(uint64_t startNs) {
    return static_cast<double>(nowNs() - startNs) * 1e-6;
}

__attribute__((always_inline)) inline double fastSin(double x) {
    int k = static_cast<int>(x * 0.3183098861838 + (x < 0.0 ? -0.5 : 0.5));
    double r = (x - k * 3.141592653589793) - k * 12246468e-23;
    double q = r * r;
    double v = r * (1.0 + q * (-0.1666666667 +
                               q * (0.0083333333 +
                                    q * (-1.984127e-4 + q * (2.75573e-6 - 2.505e-8 * q)))));
    return (k & 1) ? -v : v;
}

__attribute__((always_inline)) inline double fastCos(double x) {
    return fastSin(x + 1.570796326795);
}

__attribute__((always_inline)) inline double fastAcos(double x) {
    double a = std::fabs(x);
    double r = (((((((-0.0012625 * a + 0.0066701) * a - 0.0170881) * a + 0.0308919) * a -
                   0.0501743) *
                      a +
                  0.088979) *
                     a -
                 0.2145988) *
                    a +
                1.5707963) *
               std::sqrt(a < 1.0 ? 1.0 - a : 0.0);
    return x < 0.0 ? 3.1415926536 - r : r;
}

__attribute__((always_inline)) inline double fastAtan2(double y, double x) {
    if (y == 0.0)
        return (std::copysign(1.0, x) == 1.0) ? std::copysign(0.0, y) : std::copysign(PI, y);
    return std::atan2(y, x);
}

__attribute__((always_inline)) inline double angleDiff(double from, double to) {
    double d = std::fmod(to - from, TWO_PI);
    return std::fmod(2.0 * d, TWO_PI) - d;
}

__attribute__((always_inline)) inline double radToDeg360(double rad) {
    return std::fmod(std::fmod(rad, TWO_PI) + TWO_PI, TWO_PI) * 180.0 / PI;
}

__attribute__((always_inline)) inline double wrapPi(double a) {
    return a - TWO_PI * std::floor((a + PI) * (1.0 / TWO_PI));
}

__attribute__((always_inline)) inline double minD(double a, double b) { return a < b ? a : b; }
__attribute__((always_inline)) inline double maxD(double a, double b) { return a > b ? a : b; }
__attribute__((always_inline)) inline double clampD(double v, double lo, double hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

struct Vec2 {
    double x = 0.0, y = 0.0;
    __attribute__((always_inline)) inline Vec2 operator+(Vec2 r) const { return {x + r.x, y + r.y}; }
    __attribute__((always_inline)) inline Vec2 operator-(Vec2 r) const { return {x - r.x, y - r.y}; }
    __attribute__((always_inline)) inline Vec2 operator*(double s) const { return {x * s, y * s}; }
};

__attribute__((always_inline)) inline double dot(Vec2 a, Vec2 b) { return a.x * b.x + a.y * b.y; }
__attribute__((always_inline)) inline double cross(Vec2 a, Vec2 b) { return a.x * b.y - a.y * b.x; }
__attribute__((always_inline)) inline double normSq(Vec2 a) { return a.x * a.x + a.y * a.y; }
__attribute__((always_inline)) inline double norm(Vec2 a) { return std::sqrt(a.x * a.x + a.y * a.y); }
__attribute__((always_inline)) inline Vec2 normalize(Vec2 a) {
    double d = norm(a);
    return d > 1e-9 ? Vec2{a.x / d, a.y / d} : Vec2{1.0, 0.0};
}

struct Move {
    double targetX = 0.0;
    double targetY = 0.0;
    int thrust = 0;

    bool operator==(const Move &o) const {
        return targetX == o.targetX && targetY == o.targetY && thrust == o.thrust;
    }
};

struct JointMove {
    Move move[2];
    bool operator==(const JointMove &o) const {
        return move[0] == o.move[0] && move[1] == o.move[1];
    }
};

struct Pod {
    double x = 0.0, y = 0.0, vx = 0.0, vy = 0.0, angleDeg = -1.0;
    int nextCp = 1, passedCp = 0, shieldCd = 0;
    bool shielded = false, boostAvail = true;
    double angleRad = 0.0;
};

__attribute__((always_inline)) inline Vec2 podPos(const Pod &p) { return {p.x, p.y}; }
__attribute__((always_inline)) inline Vec2 podVel(const Pod &p) { return {p.vx, p.vy}; }

__attribute__((always_inline)) inline void setAngleDeg(Pod &p, double deg) {
    p.angleDeg = deg;
    p.angleRad = deg * DEG_TO_RAD;
}

__attribute__((always_inline)) inline Move makeAimMove(const Pod &p, double heading, int thrust) {
    return {std::floor(p.x + fastCos(heading) * 1e5 + 0.5),
            std::floor(p.y + fastSin(heading) * 1e5 + 0.5), thrust};
}

__attribute__((always_inline)) inline Move aimToward(const Pod &p, Vec2 target, int thrust) {
    if (p.shieldCd > 0 && thrust != THRUST_SHIELD) thrust = 0;
    if (thrust == THRUST_BOOST && !p.boostAvail) thrust = MAX_THRUST;
    Vec2 d = target - podPos(p);
    double a = fastAtan2(d.y, d.x);
    if (p.angleDeg >= 0.0) {
        a = p.angleRad + clampD(angleDiff(p.angleRad, a), -MAX_TURN_RAD, MAX_TURN_RAD);
    }
    return makeAimMove(p, a, thrust);
}

struct Track {
    int laps = 3;
    int numCp = 0;
    int totalCp = 0;
    int cpX[MAX_CHECKPOINTS] = {};
    int cpY[MAX_CHECKPOINTS] = {};
    Vec2 cp[MAX_CHECKPOINTS] = {};
    Vec2 segDir[MAX_CHECKPOINTS] = {};
    double segLen[MAX_CHECKPOINTS] = {};
    double turnSharpness[MAX_CHECKPOINTS] = {};
    double remDist[MAX_CHECKPOINTS][32] = {};
    double maxRemSeg[MAX_CHECKPOINTS][32] = {};
    double remTurns[MAX_CHECKPOINTS][32] = {};
    double velCoeff[64] = {};
    double thrustDist[64] = {};
    double dragPow[46] = {};
    double stepGain[46] = {};

    void init(int nLaps, int cpCount, const int *coords) {
        laps = nLaps;
        numCp = cpCount;
        totalCp = nLaps * cpCount;
        for (int i = 0; i < numCp; ++i) {
            cpX[i] = coords[2 * i];
            cpY[i] = coords[2 * i + 1];
            cp[i] = {static_cast<double>(cpX[i]), static_cast<double>(cpY[i])};
        }
        for (int i = numCp; i < MAX_CHECKPOINTS; ++i) {
            cpX[i] = cpY[i] = 0;
            cp[i] = {0.0, 0.0};
        }
        precompute();
    }

    void precompute() {
        for (int i = 0; i < MAX_CHECKPOINTS; ++i) {
            if (i < numCp) {
                Vec2 d = cp[(i + 1) % numCp] - cp[i];
                segLen[i] = norm(d);
                segDir[i] = normalize(d);
            } else {
                segDir[i] = {0.0, 0.0};
                segLen[i] = turnSharpness[i] = 0.0;
            }
        }
        for (int i = 0; i < numCp; ++i) {
            turnSharpness[i] = 0.5 * (1.0 - dot(segDir[(i + numCp - 1) % numCp], segDir[i]));
        }
        for (int x = 0; x < numCp; ++x) {
            for (int r = 0; r < 32; ++r) {
                double dist = 0.0, maxSeg = 0.0, turns = 0.0;
                for (int k = 2; k <= r; ++k) {
                    int idx = (x + k - 2) % numCp;
                    double l = segLen[idx];
                    dist += l;
                    if (l > maxSeg) maxSeg = l;
                    if (k < r) turns += turnSharpness[(idx + 1) % numCp];
                }
                remDist[x][r] = dist;
                maxRemSeg[x][r] = maxSeg;
                remTurns[x][r] = turns;
            }
        }
        double p = 1.0;
        for (int k = 0; k < 64; ++k) {
            if (k <= 45) {
                dragPow[k] = p;
                double c = (1.0 - p) / 0.15;
                velCoeff[k] = c;
                thrustDist[k] = k * (4000.0 / 3.0) - (3400.0 / 3.0) * c;
                stepGain[k] = (4000.0 / 3.0) - (3400.0 / 3.0) * p;
                p *= 0.85;
            } else {
                velCoeff[k] = 0.0;
                thrustDist[k] = 1e30;
            }
        }
    }
};

__attribute__((always_inline)) inline bool segmentHitsCheckpoint(double x0, double y0, double x1,
                                                                 double y1, double cpX,
                                                                 double cpY) {
    const double dx = x1 - x0, dy = y1 - y0;
    const double cx = cpX - x0, cy = cpY - y0;
    const double lenSq = dx * dx + dy * dy;
    const double along = cx * dx + cy * dy;
    if (along <= 0.0) return cx * cx + cy * cy < CP_RADIUS_SQ;
    if (along >= lenSq) {
        const double ex = cpX - x1, ey = cpY - y1;
        const double distSq = ex * ex + ey * ey;
        return distSq < CP_RADIUS_SQ || (distSq == CP_RADIUS_SQ && along > lenSq);
    }
    const double cr = cx * dy - cy * dx;
    return cr * cr < CP_RADIUS_SQ * lenSq;
}

__attribute__((always_inline)) inline double segmentCheckpointTime(double x0, double y0, double x1,
                                                                   double y1, double cpX,
                                                                   double cpY) {
    double rx = x0 - cpX, ry = y0 - cpY;
    double c = rx * rx + ry * ry - CP_RADIUS_SQ;
    if (c <= 0.0) return 0.0;
    double dx = x1 - x0, dy = y1 - y0;
    double a = dx * dx + dy * dy;
    if (a <= 0.0) return 0.0;
    double b = rx * dx + ry * dy;
    double disc = b * b - a * c;
    if (disc < 0.0) disc = 0.0;
    double s = c / (-b + std::sqrt(disc));
    return s < 0.0 ? 0.0 : (s > 1.0 ? 1.0 : s);
}

__attribute__((always_inline)) inline void resolveCollision(Pod &a, Pod &b) {
    double invMassA = a.shielded ? 0.1 : 1.0;
    double invMassB = b.shielded ? 0.1 : 1.0;
    double dx = b.x - a.x, dy = b.y - a.y;
    double dist = std::sqrt(dx * dx + dy * dy);
    if (dist == 0.0) {
        dx = 1.0;
        dy = 0.0;
    } else {
        dx /= dist;
        dy /= dist;
    }
    double impulse = (dx * (a.vx - b.vx) + dy * (a.vy - b.vy)) / (invMassA + invMassB);
    impulse = impulse < 120.0 ? impulse + 120.0 : impulse + impulse;
    double fx = dx * -impulse, fy = dy * -impulse;
    a.vx += fx * invMassA;
    a.vy += fy * invMassA;
    b.vx -= fx * invMassB;
    b.vy -= fy * invMassB;
    if (dist <= CONTACT_DIST) {
        double sep = -(dist - CONTACT_DIST) * 0.5 + 1e-5;
        a.x += dx * -sep;
        a.y += dy * -sep;
        b.x += dx * sep;
        b.y += dy * sep;
    }
}

struct GameState {
    Pod pods[4];
    int timeout[2] = {99, 99};
    int teamPassed[2] = {0, 0};
    int turn = 0;
    int collisions = 0;
    int8_t winner = -1;
    bool terminal = false;

    static void accelerate(Pod &p, const Move &cmd) {
        p.shielded = false;
        int effThrust;
        int req = cmd.thrust;
        if (req == THRUST_SHIELD) {
            p.shielded = true;
            p.shieldCd = 3;
            effThrust = 0;
        } else if (p.shieldCd > 0) {
            p.shieldCd -= 1;
            effThrust = 0;
            if (req == THRUST_BOOST) p.boostAvail = false;
        } else if (req == THRUST_BOOST) {
            effThrust = p.boostAvail ? BOOST_THRUST : MAX_THRUST;
            p.boostAvail = false;
        } else {
            effThrust = req < MAX_THRUST ? (req > 0 ? req : 0) : MAX_THRUST;
        }
        if (cmd.targetX == p.x && cmd.targetY == p.y) return;
        double heading = fastAtan2(cmd.targetY - p.y, cmd.targetX - p.x);
        if (p.angleDeg >= 0.0) {
            double diff = angleDiff(p.angleRad, heading);
            if (diff < -MAX_TURN_RAD)
                heading = p.angleRad - MAX_TURN_RAD;
            else if (diff > MAX_TURN_RAD)
                heading = p.angleRad + MAX_TURN_RAD;
        }
        p.angleRad = heading;
        p.angleDeg = radToDeg360(heading);
        p.vx += std::cos(heading) * effThrust;
        p.vy += std::sin(heading) * effThrust;
    }

    __attribute__((always_inline)) inline void checkCheckpoint(const Track &tr, int i, double x0,
                                                               double y0, double x1, double y1,
                                                               double t0, double t1,
                                                               double *finishTime) {
        Pod &p = pods[i];
        if (p.passedCp < tr.totalCp &&
            segmentHitsCheckpoint(x0, y0, x1, y1, tr.cpX[p.nextCp], tr.cpY[p.nextCp])) {
            if (finishTime) {
                finishTime[i] = t0 + segmentCheckpointTime(x0, y0, x1, y1, tr.cpX[p.nextCp],
                                                           tr.cpY[p.nextCp]) *
                                         (t1 - t0);
            }
            p.passedCp += 1;
            p.nextCp = (p.nextCp + 1) % tr.numCp;
        }
    }

    bool applyMoves(const Track &tr, const Move *moves, int collisionOrderXor = 0) {
        if (terminal) return true;
        for (int i = 0; i < 4; ++i) accelerate(pods[i], moves[i]);
        return simulatePhysics(tr, collisionOrderXor);
    }

    bool finalizeTurn(const Track &tr, const double finishTime[4], int colCount) {
        collisions = colCount;
        timeout[0] -= 1;
        timeout[1] -= 1;
        bool team0Done = pods[0].passedCp >= tr.totalCp || pods[1].passedCp >= tr.totalCp;
        bool team1Done = pods[2].passedCp >= tr.totalCp || pods[3].passedCp >= tr.totalCp;
        if (team0Done || team1Done) {
            if (!(team0Done && team1Done)) return setWinner(team1Done ? 1 : 0);
            double t0 = 2.0, t1 = 2.0;
            for (int k = 0; k < 2; ++k) {
                if (pods[k].passedCp >= tr.totalCp && finishTime[k] < t0) t0 = finishTime[k];
                if (pods[2 + k].passedCp >= tr.totalCp && finishTime[2 + k] < t1)
                    t1 = finishTime[2 + k];
            }
            return setWinner(t0 < t1 ? 0 : (t1 < t0 ? 1 : RESULT_DRAW));
        }
        for (int side = 0; side < 2; ++side) {
            int s = pods[side * 2].passedCp + pods[side * 2 + 1].passedCp;
            if (s > teamPassed[side]) {
                teamPassed[side] = s;
                timeout[side] = 100;
            }
        }
        if (timeout[0] < 0 || timeout[1] < 0) {
            return setWinner((timeout[0] < 0 && timeout[1] < 0) ? RESULT_DRAW
                                                                : (timeout[0] < 0 ? 1 : 0));
        }
        if (turn >= MAX_TURNS) return setWinner(tiebreakWinner(tr));
        return false;
    }

    bool simulatePhysics(const Track &tr, int collisionOrderXor = 0) {
        turn += 1;
        double prevX[4], prevY[4];
        double prevT[4] = {0.0, 0.0, 0.0, 0.0};
        double finishTime[4] = {2.0, 2.0, 2.0, 2.0};
        for (int k = 0; k < 4; ++k) {
            prevX[k] = pods[k].x;
            prevY[k] = pods[k].y;
        }
        double remT = 1.0;
        int colCount = 0;
        while (remT > 0.0 && colCount < MAX_COLLISION_ITERS) {
            double bestT = remT;
            int colA = -1, colB = -1;
            for (int hi = 3; hi > 0; --hi) {
                for (int lo = hi - 1; lo >= 0; --lo) {
                    int i = hi ^ collisionOrderXor;
                    int j = lo ^ collisionOrderXor;
                    const Pod &a = pods[i];
                    const Pod &b = pods[j];
                    double dx = a.x - b.x, dy = a.y - b.y;
                    double dvx = a.vx - b.vx, dvy = a.vy - b.vy;
                    double C = dx * dx + dy * dy - CONTACT_DIST_SQ;
                    double tHit;
                    if (C <= 0.0) {
                        tHit = 0.0;
                    } else {
                        double B = dx * dvx + dy * dvy;
                        if (B >= 0.0) continue;
                        double A = dvx * dvx + dvy * dvy;
                        double disc = B * B - A * C;
                        if (disc < 0.0) continue;
                        tHit = (-B - std::sqrt(disc)) / A;
                    }
                    if (tHit <= bestT) {
                        bestT = tHit;
                        colA = i;
                        colB = j;
                    }
                }
            }
            if (colA < 0) break;
            for (int k = 0; k < 4; ++k) {
                pods[k].x += pods[k].vx * bestT;
                pods[k].y += pods[k].vy * bestT;
            }
            remT -= bestT;
            colCount++;
            resolveCollision(pods[colA], pods[colB]);
            if (remT > 0.0) {
                for (int k = 0; k < 4; ++k) {
                    checkCheckpoint(tr, k, prevX[k], prevY[k], pods[k].x, pods[k].y, prevT[k],
                                    1.0 - remT, finishTime);
                    prevX[k] = pods[k].x;
                    prevY[k] = pods[k].y;
                    prevT[k] = 1.0 - remT;
                }
            }
        }
        for (int k = 0; k < 4; ++k) {
            Pod &p = pods[k];
            p.x = std::floor(p.x + p.vx * remT + 0.5) + 0.0;
            p.y = std::floor(p.y + p.vy * remT + 0.5) + 0.0;
            checkCheckpoint(tr, k, prevX[k], prevY[k], p.x, p.y, prevT[k], 1.0, finishTime);
            p.vx = std::trunc(p.vx * 0.85) + 0.0;
            p.vy = std::trunc(p.vy * 0.85) + 0.0;
        }
        return finalizeTurn(tr, finishTime, colCount);
    }

    int comparePods(const Track &tr, int i, int j) const {
        const Pod &a = pods[i];
        const Pod &b = pods[j];
        if (a.passedCp != b.passedCp) return a.passedCp > b.passedCp ? -1 : 1;
        double ax = a.x - tr.cpX[a.nextCp], ay = a.y - tr.cpY[a.nextCp];
        double bx = b.x - tr.cpX[b.nextCp], by = b.y - tr.cpY[b.nextCp];
        double da = ax * ax + ay * ay, db = bx * bx + by * by;
        return da < db ? -1 : (da > db ? 1 : 0);
    }

    int bestPodOf(const Track &tr, int side) const {
        return comparePods(tr, 2 * side + 1, 2 * side) < 0 ? 2 * side + 1 : 2 * side;
    }

    int tiebreakWinner(const Track &tr) const {
        const int c = comparePods(tr, bestPodOf(tr, 1), bestPodOf(tr, 0));
        return c < 0 ? 1 : (c > 0 ? 0 : RESULT_DRAW);
    }

    bool setWinner(int w) {
        terminal = true;
        winner = static_cast<int8_t>(w);
        return true;
    }
};

struct PodGeom {
    Vec2 toCp, dirToCp, headingVec;
    double dist = 0.0, clampedDist = 1.0, futureDist = 0.0, driftMiss = -1.0;
    double speedSq = 0.0, velDotToCp = 0.0;
};

__attribute__((always_inline)) inline int timeoutElapsed(const GameState &g, int side) {
    int elapsed = (g.teamPassed[side] > 0 ? 100 : 99) - g.timeout[side];
    return elapsed < 0 ? 0 : (elapsed > 100 ? 100 : elapsed);
}

__attribute__((always_inline)) inline double driftClosestSq(const Pod &p, const PodGeom &m,
                                                            double dragSum) {
    double a = m.speedSq * dragSum * dragSum;
    double t = a > 1.0 ? dragSum * clampD(m.velDotToCp * dragSum / a, 0.0, 1.0) : 0.0;
    return normSq(Vec2{p.vx * t - m.toCp.x, p.vy * t - m.toCp.y});
}

__attribute__((always_inline)) inline double coastClosestSq(const Track &tr, const Pod &p,
                                                            int steps) {
    Vec2 r = {p.x - tr.cp[p.nextCp].x, p.y - tr.cp[p.nextCp].y};
    Vec2 s = Vec2{p.vx, p.vy} * tr.velCoeff[steps];
    double a = normSq(s);
    return normSq(r + s * (a > 1.0 ? clampD(-dot(r, s) / a, 0.0, 1.0) : 0.0));
}

__attribute__((always_inline)) inline bool canCoastIntoCp(const Track &tr, const Pod &p,
                                                          int steps) {
    return coastClosestSq(tr, p, steps) < 308025.0;
}

__attribute__((always_inline)) inline double estimateEta(const Track &tr, const Pod &p,
                                                         const PodGeom *m = nullptr) {
    Vec2 toCp = m ? m->toCp : tr.cp[p.nextCp] - Vec2{p.x, p.y};
    Vec2 vel = {p.vx, p.vy};
    double d = m ? m->clampedDist : maxD(1.0, norm(toCp));
    double invD = 1.0 / d;
    double rem = maxD(0.0, d - 540.0);
    double vAlong = (m ? m->velDotToCp : dot(toCp, vel)) * invD;
    double eta = 45.0, ang = 0.0;
    if (rem <= 0.0) {
        eta = 0.0;
    } else if (!p.shieldCd && vAlong > -200.0) {
        if (tr.thrustDist[45] + vAlong * tr.velCoeff[45] >= rem) {
            int k = 0;
            for (int step = 32; step; step >>= 1) {
                if (tr.thrustDist[k + step] + vAlong * tr.velCoeff[k + step] < rem) k += step;
            }
            eta = k + (rem - tr.thrustDist[k] - vAlong * tr.velCoeff[k]) /
                          (vAlong * tr.dragPow[k] + tr.stepGain[k]);
        }
    } else {
        double distAcc = 0.0;
        for (int k = 0; k < 45; ++k) {
            double spd = vAlong + (k < p.shieldCd ? 0.0 : 200.0);
            if (spd > 0.0 && distAcc + spd >= rem) {
                eta = k + (rem - distAcc) / spd;
                break;
            }
            distAcc += spd;
            vAlong = spd * 0.85;
        }
    }
    if (p.angleDeg >= 0.0) {
        Vec2 hVec = m ? m->headingVec : Vec2{fastCos(p.angleRad), fastSin(p.angleRad)};
        ang = fastAcos(clampD(dot(hVec, toCp) * invD, -1.0, 1.0));
    }
    return eta + maxD(0.0, ang - MAX_TURN_RAD) * 1.25 +
           std::fabs(cross(vel, toCp)) * invD * (1.0 / 1200.0);
}

__attribute__((always_inline)) inline double estimateProgress(const Track &tr, const Pod &p,
                                                              PodGeom *outGeom = nullptr) {
    int remCp = tr.totalCp - p.passedCp;
    int remClamped = remCp < 0 ? 0 : (remCp > 31 ? 31 : remCp);
    Vec2 toCp = {tr.cp[p.nextCp].x - p.x, tr.cp[p.nextCp].y - p.y};
    Vec2 vel = {p.vx, p.vy};
    double dist = norm(toCp);
    double clampedDist = maxD(1.0, dist);
    double futureDist = tr.remDist[p.nextCp][remClamped];
    double maxSeg = tr.maxRemSeg[p.nextCp][remClamped];
    double turnCost = tr.remTurns[p.nextCp][remClamped];
    double exitBonus = 0.0, cornerPen = 0.0;
    Vec2 dirToCp = toCp * (1.0 / clampedDist);
    Vec2 hVec = p.angleDeg >= 0.0 ? Vec2{fastCos(p.angleRad), fastSin(p.angleRad)} : dirToCp;
    PodGeom m = {toCp, dirToCp, hVec, dist, clampedDist, futureDist, -1.0, normSq(vel),
                 dot(toCp, vel)};
    if (remCp <= 0) {
        if (outGeom) *outGeom = m;
        return -8.0;
    }
    double totalDist = maxD(0.0, clampedDist - 540.0) + futureDist;
    double vAlong = m.velDotToCp / clampedDist;
    double vCross = std::fabs(cross(vel, dirToCp));
    double align = dot(hVec, dirToCp);
    if (remCp > 1) {
        cornerPen = 1.6 * (0.5 * (1.0 - dot(dirToCp, tr.segDir[p.nextCp]))) + 1.2 * turnCost;
        if (clampedDist < 2000.0) {
            double miss = std::sqrt(driftClosestSq(p, m, 3.186625));
            m.driftMiss = miss;
            if (miss < 555.0) {
                Vec2 toNext = tr.cp[(p.nextCp + 1) % tr.numCp] - Vec2{p.x, p.y};
                align = 0.25 * align + 0.75 * (dot(hVec, toNext) / maxD(1.0, norm(toNext)));
                exitBonus = 0.65 * dot(vel, tr.segDir[p.nextCp]);
            } else if (clampedDist < 1300.0) {
                exitBonus = 0.3 * dot(vel, tr.segDir[p.nextCp]);
            }
        }
    }
    if (outGeom) *outGeom = m;
    double score = (totalDist - 2.05 * vAlong + 0.25 * vCross - 165.0 * align - exitBonus) *
                       (1.0 / 960.0) +
                   cornerPen + 0.28 * p.shieldCd;
    if (p.boostAvail && ((remCp > 1 && maxSeg > 4500.0) || clampedDist > 4500.0)) score -= 0.5;
    return score;
}

__attribute__((always_inline)) inline int selectLeadPod(const GameState &g, int side,
                                                        const double prog[4]) {
    int a = 2 * side, b = a + 1;
    if (g.pods[a].passedCp > g.pods[b].passedCp && prog[a] <= prog[b] + 2.2) return a;
    if (g.pods[b].passedCp > g.pods[a].passedCp && prog[b] <= prog[a] + 2.2) return b;
    return prog[a] <= prog[b] ? a : b;
}

__attribute__((always_inline)) inline void assignRoles(const Track &tr, const GameState &g,
                                                       int side, int order[4],
                                                       double *outProg = nullptr,
                                                       PodGeom *outGeom = nullptr) {
    double localProg[4];
    double *prog = outProg ? outProg : localProg;
    for (int i = 0; i < 4; ++i)
        prog[i] = estimateProgress(tr, g.pods[i], outGeom ? &outGeom[i] : nullptr);
    int myLead = selectLeadPod(g, side, prog);
    int oppLead = selectLeadPod(g, 1 - side, prog);
    order[0] = myLead;
    order[1] = myLead ^ 1;
    order[2] = oppLead;
    order[3] = oppLead ^ 1;
}

inline bool isTimeoutUnreachable(const Track &tr, const GameState &g, int side) {
    int rem = g.timeout[side];
    if (rem > 15) return false;
    if (rem < 0) return true;
    double wDrag[16], wSum[17] = {};
    double f = 1.0;
    for (int i = 0; i <= rem; ++i) {
        wDrag[i] = (1.0 - (f *= 0.85)) / 0.15;
        wSum[i + 1] = wSum[i] + wDrag[i];
    }
    for (int z = 0; z < 2; ++z) {
        const Pod &p = g.pods[2 * side + z];
        Vec2 q = podPos(p) - tr.cp[p.nextCp];
        Vec2 u = podVel(p);
        Vec2 fwd = {fastCos(p.angleRad), fastSin(p.angleRad)};
        int cd = p.shieldCd;
        int boostExtra = p.boostAvail ? 450 : 0;
        for (int m = 0; m <= rem; ++m) {
            double uSq = normSq(u);
            double rad = 615.0 + 2.0 * m;
            double maxReach = rad + 2.0 +
                              (m < cd ? 0.0 : 200.0 * wSum[m - cd + 1] + boostExtra * wDrag[m - cd]);
            Vec2 closest = q + u * (uSq > 1.0 ? clampD(-dot(q, u) / uSq, 0.0, 1.0) : 0.0);
            double rSq = normSq(closest);
            if (rSq <= rad * rad) return false;
            if (rSq <= maxReach * maxReach) {
                if (p.angleDeg < 0.0) return false;
                auto canReachDir = [&](Vec2 nDir, double angOff) {
                    double a = 0.0, b = 0.0, c = 0.0, e = 0.0;
                    for (int k = cd; k <= m; ++k) {
                        if (double o = angOff - (k + 1) * MAX_TURN_RAD; o < 1.570796) {
                            double h = o > 0.0 ? fastCos(o) : 1.0;
                            double x = wDrag[m - k] * h;
                            c += x;
                            e = maxD(e, x);
                            if (k < m) {
                                double v = wDrag[m - 1 - k] * h;
                                a += v;
                                b = maxD(b, v);
                            }
                        }
                    }
                    return -dot(q, nDir) <= rad + 200.0 * a + boostExtra * b ||
                           -dot(q + u, nDir) <= rad + 2.0 + 200.0 * c + boostExtra * e;
                };
                Vec2 nDir = closest * (-1.0 / std::sqrt(rSq));
                double ang = fastAcos(clampD(dot(fwd, nDir), -1.0, 1.0));
                double ang2 = ang + 0.62832;
                if (canReachDir(nDir, ang)) {
                    if (ang <= 0.62832) return false;
                    double sgn = cross(nDir, fwd) < 0.0 ? 0.587785 : -0.587785;
                    Vec2 rotDir = ang2 < PI ? Vec2{nDir.x * 0.809017 - nDir.y * sgn,
                                                   nDir.x * sgn + nDir.y * 0.809017}
                                            : fwd * -1.0;
                    if (canReachDir(rotDir, minD(PI, ang2))) return false;
                }
            }
            q = q + u;
            u = u * 0.85;
        }
    }
    return true;
}

} // namespace mpr
