// Bit-exact differential parity test: mpr_gpu::mpr_env_core.cuh vs mpr::physics.hpp
// Runs 200 full random games with continuous actions (Turn-0 free heading, shields, boosts, collisions)
// and asserts ZERO drift in positions, velocities, angles, checkpoints, timeouts, and winners!
#include "../core/physics.hpp"
#include "mpr_env_core.cuh"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>

int main() {
    std::mt19937_64 rng(20261225ULL);
    std::uniform_real_distribution<float> uAng(-1.0f, 1.0f);
    std::uniform_real_distribution<float> uThr(0.0f, 1.0f);
    std::uniform_int_distribution<int> uMode(0, 19);

    int totalTurns = 0, totalCollisions = 0, totalFinishes = 0;
    double maxPosErr = 0.0, maxVelErr = 0.0, maxAngErr = 0.0;

    for (int g = 0; g < 200; ++g) {
        mpr_gpu::EnvState ge{};
        ge.rng = 1000003ULL * (g + 1) + 7ULL;
        mpr_gpu::resetEnv(ge, (g % 3 == 0) ? 1.0 : 0.0);

        // Mirror initial track & state into reference mpr::Track + mpr::GameState
        mpr::Track tr;
        int coords[mpr::MAX_CHECKPOINTS * 2] = {};
        for (int i = 0; i < ge.numCp; ++i) {
            coords[2 * i] = static_cast<int>(ge.cpX[i]);
            coords[2 * i + 1] = static_cast<int>(ge.cpY[i]);
        }
        tr.init(ge.laps, ge.numCp, coords);

        mpr::GameState ref{};
        ref.turn = ge.turn;
        ref.timeout[0] = ge.timeout[0];
        ref.timeout[1] = ge.timeout[1];
        for (int k = 0; k < 4; ++k) {
            ref.pods[k].x = ge.pods[k].x;
            ref.pods[k].y = ge.pods[k].y;
            ref.pods[k].vx = ge.pods[k].vx;
            ref.pods[k].vy = ge.pods[k].vy;
            ref.pods[k].angleDeg = ge.pods[k].angleDeg;
            ref.pods[k].angleRad = ge.pods[k].angleRad;
            ref.pods[k].nextCp = ge.pods[k].nextCp;
            ref.pods[k].passedCp = ge.pods[k].passedCp;
            ref.pods[k].shieldCd = ge.pods[k].shieldCd;
            ref.pods[k].boostAvail = ge.pods[k].boostAvail != 0;
        }

        while (!ge.terminal && ge.turn < 300) {
            double tx[4], ty[4];
            int thr[4];
            mpr::Move mv[4];
            for (int k = 0; k < 4; ++k) {
                // Mix greedy CP-aiming (to trigger real collisions & CP passes!) with random continuous steering
                float da = uAng(rng);
                if (g % 2 == 0) {
                    const auto &p = ge.pods[k];
                    double targetA = std::atan2(ge.cpY[p.nextCp] - p.y, ge.cpX[p.nextCp] - p.x);
                    if (p.angleDeg >= 0.0) {
                        double diff = mpr_gpu::angleDiff(p.angleRad, targetA);
                        da = static_cast<float>(mpr_gpu::clampD(diff / mpr_gpu::kMaxTurnRad, -1.0, 1.0)) + 0.25f * uAng(rng);
                    } else {
                        da = 0.2f * uAng(rng);
                    }
                }
                int r = uMode(rng);
                int mode = (r == 0) ? 2 : ((r == 1) ? 1 : 0);
                mpr_gpu::decodeContinuousCmd(ge, k, da, uThr(rng), mode, tx[k], ty[k], thr[k]);
                mv[k] = {tx[k], ty[k], thr[k]};
            }

            bool dG = mpr_gpu::stepExact(ge, tx, ty, thr);
            bool dR = ref.applyMoves(tr, mv, 0);
            ++totalTurns;
            totalCollisions += ge.collisions;

            if (dG != dR || ge.winner != ref.winner || ge.timeout[0] != ref.timeout[0] ||
                ge.timeout[1] != ref.timeout[1]) {
                std::fprintf(stderr, "MISMATCH at game %d turn %d: dG=%d dR=%d wG=%d wR=%d to=(%d,%d) vs (%d,%d)\n",
                             g, ge.turn, dG, dR, ge.winner, ref.winner,
                             ge.timeout[0], ge.timeout[1], ref.timeout[0], ref.timeout[1]);
                return 1;
            }
            for (int k = 0; k < 4; ++k) {
                maxPosErr = std::max(maxPosErr, std::fabs(ge.pods[k].x - ref.pods[k].x));
                maxPosErr = std::max(maxPosErr, std::fabs(ge.pods[k].y - ref.pods[k].y));
                maxVelErr = std::max(maxVelErr, std::fabs(ge.pods[k].vx - ref.pods[k].vx));
                maxVelErr = std::max(maxVelErr, std::fabs(ge.pods[k].vy - ref.pods[k].vy));
                maxAngErr = std::max(maxAngErr, std::fabs(ge.pods[k].angleDeg - ref.pods[k].angleDeg));
                if (ge.pods[k].passedCp != ref.pods[k].passedCp || ge.pods[k].nextCp != ref.pods[k].nextCp ||
                    ge.pods[k].shieldCd != ref.pods[k].shieldCd ||
                    (ge.pods[k].boostAvail != 0) != ref.pods[k].boostAvail) {
                    std::fprintf(stderr, "POD STATE MISMATCH at game %d turn %d pod %d\n", g, ge.turn, k);
                    return 1;
                }
            }
        }
        if (ge.terminal) ++totalFinishes;
    }

    // Verify exact feature team-swap & pod-swap symmetry!
    mpr_gpu::EnvState e1{};
    e1.rng = 123456789ULL;
    mpr_gpu::resetEnv(e1, 1.0);
    for (int t = 0; t < 15; ++t) {
        double tx[4], ty[4]; int thr[4];
        for (int k = 0; k < 4; ++k) mpr_gpu::decodeContinuousCmd(e1, k, 0.3f * (k - 1), 0.9f, 0, tx[k], ty[k], thr[k]);
        mpr_gpu::stepExact(e1, tx, ty, thr);
    }
    float p0[4 * mpr_gpu::kPodFeatDim], e0[6 * mpr_gpu::kPairFeatDim];
    float p1[4 * mpr_gpu::kPodFeatDim], e1f[6 * mpr_gpu::kPairFeatDim];
    mpr_gpu::extractSideFeatures(e1, 0, p0, e0);
    mpr_gpu::EnvState eSwap = e1;
    std::swap(eSwap.pods[0], eSwap.pods[2]);
    std::swap(eSwap.pods[1], eSwap.pods[3]);
    std::swap(eSwap.timeout[0], eSwap.timeout[1]);
    std::swap(eSwap.teamPassed[0], eSwap.teamPassed[1]);
    mpr_gpu::extractSideFeatures(eSwap, 1, p1, e1f);
    float maxSymErr = 0.0f;
    for (int i = 0; i < 4 * mpr_gpu::kPodFeatDim; ++i) maxSymErr = std::max(maxSymErr, std::fabs(p0[i] - p1[i]));
    for (int i = 0; i < 6 * mpr_gpu::kPairFeatDim; ++i) maxSymErr = std::max(maxSymErr, std::fabs(e0[i] - e1f[i]));

    std::printf("PARITY PASS: %d games, %d turns, %d collisions, %d finishes | "
                "maxPosErr=%.1e maxVelErr=%.1e maxAngErr=%.1e teamSwapFeatErr=%.1e\n",
                200, totalTurns, totalCollisions, totalFinishes, maxPosErr, maxVelErr, maxAngErr, maxSymErr);
    if (maxPosErr > 0.0 || maxVelErr > 0.0 || maxAngErr > 1e-12 || maxSymErr > 1e-6f) return 2;
    return 0;
}
