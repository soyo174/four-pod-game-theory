#pragma once
// L1 Belief, Public History & Explicit Cross-Turn Team Commitment.
// Replaces all global singletons (gState, gHyps, gTrack, gPodInput, gLastOwnMoves).
#include "contact.hpp"

namespace mpr {

struct Readings {
    int v[4][6] = {};
    bool equal(const Readings &other) const { return std::memcmp(v, other.v, sizeof(v)) == 0; }
    void fromState(const GameState &g) {
        for (int k = 0; k < 4; ++k) {
            const Pod &p = g.pods[k];
            int *a = v[k];
            a[0] = static_cast<int>(p.x);
            a[1] = static_cast<int>(p.y);
            a[2] = static_cast<int>(p.vx);
            a[3] = static_cast<int>(p.vy);
            a[4] = p.angleDeg < 0.0 ? -1 : static_cast<int>(std::floor(p.angleDeg + 0.5));
            a[5] = p.nextCp;
        }
    }
    void fromRawInput(const int raw[4][6]) { std::memcpy(v, raw, sizeof(v)); }
};

// Publicly observable history summary. Guaranteed to contain zero hidden
// opponent angle/boost/shield/collision fields.
struct Public {
    Readings obs;
    int gates[4] = {};
    int clock[2] = {99, 99};
    int tick = 0;

    void startFrom(const GameState &g, const int rawInput[4][6]) {
        obs.fromRawInput(rawInput);
        for (int k = 0; k < 4; ++k) gates[k] = g.pods[k].passedCp;
        for (int s = 0; s < 2; ++s) clock[s] = g.timeout[s];
        tick = g.turn;
    }

    void startFromState(const GameState &g) {
        obs.fromState(g);
        for (int k = 0; k < 4; ++k) gates[k] = g.pods[k].passedCp;
        for (int s = 0; s < 2; ++s) clock[s] = g.timeout[s];
        tick = g.turn;
    }

    void advanceFrom(const Track &tr, const Public &old, const GameState &g) {
        obs.fromState(g);
        tick = old.tick + 1;
        for (int s = 0; s < 2; ++s) clock[s] = std::max(0, old.clock[s] - 1);
        for (int k = 0; k < 4; ++k) {
            int d = (obs.v[k][5] - old.obs.v[k][5] + tr.numCp) % tr.numCp;
            gates[k] = old.gates[k] + d;
            if (d) clock[k / 2] = 100;
        }
    }

    // Reconstruct legal observation view for side `s` (own private shield/boost only).
    GameState view(int s, const GameState &g) const {
        GameState b{};
        b.turn = tick;
        for (int k = 0; k < 4; ++k) {
            auto &p = b.pods[k];
            const int *a = obs.v[k];
            p.x = a[0];
            p.y = a[1];
            p.vx = a[2];
            p.vy = a[3];
            p.nextCp = a[5];
            setAngleDeg(p, a[4]);
            p.passedCp = gates[k];
            p.boostAvail = (k / 2 != s) || g.pods[k].boostAvail;
            p.shieldCd = (k / 2 == s) ? g.pods[k].shieldCd : 0;
            b.teamPassed[k / 2] += gates[k];
            b.timeout[k / 2] = clock[k / 2];
        }
        return b;
    }
};

// Explicit cross-turn commitment state per pod (6 interpretable floats -> X_pod[58..63]).
struct PodCommitment {
    float roleRun = 0.0f;       // [0, 1] probability/commitment to primary racing/relay
    float roleIntercept = 0.0f; // [0, 1] commitment to intercept/clear enemy
    int commitAge = 0;          // consecutive turns holding this commitment
    Vec2 goalWorld = {0.0, 0.0};
    bool valid = false;
};

struct TeamCommitment {
    PodCommitment pod[4]; // indices 0..1 own, 2..3 opponent (0/invalid if unknown)
    void reset() { *this = {}; }
};

struct Hypothesis {
    GameState state;
    double cost = 0.0;
    bool operator<(const Hypothesis &b) const { return cost < b.cost; }
};

// Complete per-match runtime context (zero global state!).
struct Context {
    Track track;
    GameState state;
    Hypothesis hyps[6];
    int numHyps = 0;
    int altHypIdx = -1;
    float altWeight = 0.0f;
    int podInput[4][6] = {};
    Move lastOwnMoves[2] = {};
    int collisionOrderXor = 0;
    uint64_t turnStartNs = 0;
    TeamCommitment commitment;

    double elapsed() const { return elapsedMs(turnStartNs); }

    void initMatch(int laps, int cpCount, const int *coords) {
        track.init(laps, cpCount, coords);
        state = {};
        numHyps = 0;
        altHypIdx = -1;
        altWeight = 0.0f;
        collisionOrderXor = 0;
        commitment.reset();
    }

    void setTurnInput(int turnNum, const int raw[4][6], uint64_t startNs) {
        std::memcpy(podInput, raw, sizeof(podInput));
        turnStartNs = startNs;
        if (turnNum == 1) {
            collisionOrderXor = normSq({static_cast<double>(podInput[0][0] - podInput[1][0]),
                                        static_cast<double>(podInput[0][1] - podInput[1][1])}) > 4e6
                                    ? 2
                                    : 0;
        }
    }

    void reconcileTurn(int turnNum) {
        altHypIdx = -1;
        altWeight = 0.0f;
        if (turnNum == 1) {
            state = {};
            for (int k = 0; k < 4; ++k) {
                Pod &p = state.pods[k];
                const int *inp = podInput[k];
                p.x = inp[0];
                p.y = inp[1];
                p.vx = inp[2];
                p.vy = inp[3];
                p.nextCp = inp[5];
                p.boostAvail = true;
                setAngleDeg(p, inp[4]);
            }
            hyps[0] = {state, 0.0};
            numHyps = 1;
            return;
        }

        auto snapToObs = [&](GameState &dst, const GameState &prev, bool fallback) {
            dst.turn = turnNum - 1;
            dst.terminal = false;
            for (int k = 0; k < 4; ++k) {
                Pod &p = dst.pods[k];
                const Pod &prevP = prev.pods[k];
                const int *inp = podInput[k];
                bool crossed = inp[5] != prevP.nextCp;
                p.passedCp = prevP.passedCp +
                             (crossed ? (inp[5] - prevP.nextCp + track.numCp) % track.numCp : 0);
                p.x = inp[0];
                p.y = inp[1];
                p.vx = inp[2];
                p.vy = inp[3];
                p.nextCp = inp[5];
                if (!fallback) {
                    if (inp[4] < 0 || std::fabs(angleDiff(p.angleRad, inp[4] * DEG_TO_RAD)) >= 0.01) {
                        setAngleDeg(p, inp[4]);
                    }
                    continue;
                }
                p.shieldCd = std::max(0, prevP.shieldCd - 1);
                if (k < 2) {
                    const Move &mv = lastOwnMoves[k];
                    if (mv.thrust == THRUST_SHIELD) p.shieldCd = 3;
                    if (mv.thrust == THRUST_BOOST) p.boostAvail = false;
                    double expectedH = prevP.angleRad;
                    if (mv.targetX != prevP.x || mv.targetY != prevP.y) {
                        double h = fastAtan2(mv.targetY - prevP.y, mv.targetX - prevP.x);
                        expectedH = prevP.angleDeg < 0.0
                                        ? h
                                        : prevP.angleRad +
                                              clampD(angleDiff(prevP.angleRad, h), -MAX_TURN_RAD,
                                                     MAX_TURN_RAD);
                    }
                    if (inp[4] >= 0 &&
                        std::fabs(angleDiff(inp[4] * DEG_TO_RAD, expectedH)) < 1.1 * DEG_TO_RAD) {
                        p.angleRad = expectedH;
                        p.angleDeg = radToDeg360(expectedH);
                    } else {
                        setAngleDeg(p, inp[4]);
                    }
                } else {
                    setAngleDeg(p, inp[4]);
                    if (p.boostAvail && !prevP.shieldCd &&
                        normSq({inp[2] / 0.85 - prevP.vx, inp[3] / 0.85 - prevP.vy}) > 176400.0) {
                        bool separated = true;
                        for (int q = 0; q < 4; ++q) {
                            if (q == k) continue;
                            double rad = 1450.0 + norm(podVel(prevP) - podVel(prev.pods[q]));
                            separated &= normSq(podPos(prevP) - podPos(prev.pods[q])) > rad * rad;
                        }
                        if (separated) p.boostAvail = false;
                    }
                }
            }
            for (int t = 0; t < 2; ++t) {
                int curPassed = dst.pods[2 * t].passedCp + dst.pods[2 * t + 1].passedCp;
                int prevPassed = prev.teamPassed[t];
                dst.teamPassed[t] = std::max(prevPassed, curPassed);
                dst.timeout[t] = curPassed > prevPassed ? 100 : std::max(0, prev.timeout[t] - 1);
            }
        };

        std::array<Hypothesis, 2400> candidates;
        int candCount = 0;
        double bestObsErr = 1e100;
        for (int h = 0; h < numHyps; ++h) {
            if (h && elapsed() >= 2.5) break;
            const Hypothesis &hyp = hyps[h];
            Move oppCands[2][20];
            int nOppCands[2] = {};
            for (int k = 0; k < 2; ++k) {
                int podIdx = 2 + k;
                const int *inp = podInput[podIdx];
                const Pod &prevP = hyp.state.pods[podIdx];
                double obsH = inp[4] < 0 ? prevP.angleRad : inp[4] * DEG_TO_RAD;
                double headings[4];
                int nH = 0;
                int thrusts[6] = {0, THRUST_SHIELD};
                int nT = 2;
                if (prevP.angleDeg < 0.0) {
                    headings[nH++] = obsH;
                } else {
                    headings[nH++] = wrapPi(prevP.angleRad +
                                            clampD(angleDiff(prevP.angleRad, obsH), -MAX_TURN_RAD,
                                                   MAX_TURN_RAD));
                    for (double step : {-MAX_TURN_RAD, 0.0, MAX_TURN_RAD}) {
                        double candH = wrapPi(prevP.angleRad + step);
                        if (std::fabs(angleDiff(candH, obsH)) < 0.04) {
                            bool dup = false;
                            for (int i = 0; i < nH; ++i)
                                dup |= std::fabs(angleDiff(headings[i], candH)) < 1e-4;
                            if (!dup && nH < 4) headings[nH++] = candH;
                        }
                    }
                }
                if (!prevP.shieldCd) {
                    thrusts[nT++] = MAX_THRUST;
                    if (prevP.boostAvail) thrusts[nT++] = THRUST_BOOST;
                    int estThr = static_cast<int>(
                        std::floor((inp[2] / 0.85 - prevP.vx) * fastCos(obsH) +
                                   (inp[3] / 0.85 - prevP.vy) * fastSin(obsH) + 0.5));
                    thrusts[nT++] = (estThr > 0 && estThr < MAX_THRUST) ? estThr : 100;
                }
                for (int i = 0; i < nH; ++i) {
                    for (int r = 0; r < nT; ++r) {
                        if (nOppCands[k] < 20)
                            oppCands[k][nOppCands[k]++] =
                                makeAimMove(prevP, headings[i], thrusts[r]);
                    }
                }
            }
            for (int i = 0; i < nOppCands[0]; ++i) {
                for (int j = 0; j < nOppCands[1]; ++j) {
                    if (candCount >= 2400) break;
                    GameState sim = hyp.state;
                    Move mv[4] = {lastOwnMoves[0], lastOwnMoves[1], oppCands[0][i], oppCands[1][j]};
                    sim.applyMoves(track, mv, collisionOrderXor);
                    double obsErr = 0.0, priorPen = 0.0;
                    for (int k = 0; k < 4; ++k) {
                        const Pod &p = sim.pods[k];
                        const int *inp = podInput[k];
                        obsErr += normSq({p.x - inp[0], p.y - inp[1]}) +
                                  normSq({p.vx - inp[2], p.vy - inp[3]}) +
                                  (p.nextCp != inp[5] ? 1e8 : 0.0);
                        if (inp[4] >= 0) {
                            double a = std::fabs(angleDiff(p.angleRad, inp[4] * DEG_TO_RAD));
                            if (a > 0.012) obsErr += 5000.0 * a;
                        }
                    }
                    if (!std::isfinite(obsErr)) continue;
                    for (int k = 0; k < 2; ++k) {
                        int t = mv[2 + k].thrust;
                        priorPen += (t == THRUST_SHIELD)
                                        ? 0.15
                                        : (t == THRUST_BOOST ? 0.25
                                                             : (t > 0 && t < MAX_THRUST ? 0.4 : 0.0));
                    }
                    bestObsErr = std::min(bestObsErr, obsErr);
                    snapToObs(sim, hyp.state, false);
                    candidates[candCount++] = {sim, hyp.cost * 0.5 + obsErr + priorPen};
                }
            }
        }
        if (!candCount || bestObsErr > 4e4) {
            GameState fb = hyps[0].state;
            snapToObs(fb, hyps[0].state, true);
            hyps[0] = {fb, 0.0};
            numHyps = 1;
            state = fb;
            return;
        }
        std::sort(candidates.begin(), candidates.begin() + candCount);
        numHyps = 0;
        for (int i = 0; i < candCount; ++i) {
            const Hypothesis &x = candidates[i];
            if (x.cost - candidates[0].cost > 50.0) break;
            bool dup = false;
            for (int j = 0; j < numHyps; ++j) {
                bool same = true;
                for (int k = 0; k < 2; ++k) {
                    same &= x.state.pods[2 + k].shieldCd == hyps[j].state.pods[2 + k].shieldCd &&
                            x.state.pods[2 + k].boostAvail == hyps[j].state.pods[2 + k].boostAvail;
                }
                dup |= same;
            }
            if (!dup) {
                hyps[numHyps++] = x;
                if (numHyps == 6) break;
            }
        }
        double baseCost = hyps[0].cost;
        for (int j = 0; j < numHyps; ++j) hyps[j].cost -= baseCost;
        state = hyps[0].state;
        if (numHyps >= 2 && hyps[1].cost < 1.5) {
            bool relevant = false;
            for (int k = 0; k < 2; ++k) {
                if (hyps[1].state.pods[2 + k].shieldCd != state.pods[2 + k].shieldCd) {
                    for (int j = 0; j < 2; ++j) {
                        if (normSq(podPos(state.pods[2 + k]) - podPos(state.pods[j])) < 256e4)
                            relevant = true;
                    }
                }
            }
            if (relevant) {
                altHypIdx = 1;
                altWeight = static_cast<float>(1.0 / (1.0 + std::exp(hyps[1].cost)));
            }
        }
    }
};

} // namespace mpr
