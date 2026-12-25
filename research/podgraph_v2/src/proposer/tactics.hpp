#pragma once
// L3 Tactical Proposer: Injects high-value geometric, interception, and timeout-survival
// joint commands into `Menu` so the solver is never blinded by a 7-action discrete prior.
#include "../geometry/certificates.hpp"
#include "../geometry/intercept.hpp"
#include "../geometry/solo_reach.hpp"
#include "continuous_policy.hpp"
#include "continuous_policy_v3.hpp"
#include "menu.hpp"
#include "model.hpp"

namespace mpr {

struct ProposerConfig {
    bool enableIntercept = true;
    bool enableSurvival = true;
    bool enableSoloReach = true;
    double minGuaranteedDelay = 2.0; // inject shield/intercept move if delay lower bound >= threshold
    const ContinuousPolicyNet *contNet = nullptr;       // optional v1/v2 continuous neural proposer
    const ContinuousPolicyV3Net *contV3Net = nullptr;   // optional v3 Plan-Conditioned continuous proposer
    ContinuousPolicyV3State *contV3Mem = nullptr;       // cross-turn commitment state (root own side only)
    int contMaxCand = 1;
};

// Build a complete, deduplicated Menu of up to `want` joint commands for `side`.
inline Menu proposeMenu(const Track &tr, const GameState &g, int side, int want,
                        const SoloReach &solo, const IModel *model,
                        const TeamCommitment &commit, const ProposerConfig &cfg) {
    want = std::clamp(want, 1, kMenuCapacity);
    Menu out;
    int ord[4];
    assignRoles(tr, g, side, ord);

    // 0. Optional GPU-RL continuous-control neural proposals (breaks 7x7 discrete macro ceiling!)
    if (cfg.contV3Net && cfg.contV3Net->loaded && cfg.contMaxCand > 0) {
        JointMove cJm = cfg.contV3Net->decide(tr, g, side, (side == 0) ? cfg.contV3Mem : nullptr);
        out.add(cJm, 0.0, kSrcNeural);
        if (out.n >= want) return out;
    } else if (cfg.contNet && cfg.contNet->loaded && cfg.contMaxCand > 0) {
        JointMove cMoves[4];
        double cFees[4];
        int nC = cfg.contNet->decideCandidates(tr, g, side, cMoves, cFees, std::min(4, cfg.contMaxCand));
        for (int i = 0; i < nC; ++i) {
            out.add(cMoves[i], cFees[i], kSrcNeural);
            if (out.n >= want) return out;
        }
    }

    // 1. Optional neural discrete top-K (Track A):
    //    - Prefer dual-branch role-equivariant policy (PodGraph-v2: scores BOTH (2s,2s+1) and (2s+1,2s)
    //      weighted by learned role_p = softmax(roleLogit01, roleLogit10), allowing dynamic role relays!)
    //    - Fall back to single-branch evalSidePolicy (V118Backend).
    float logits01[50] = {}, logits10[50] = {};
    bool usedDual = model && model->evalSidePolicyDual(tr, g, side, commit, solo, logits01, logits10);
    bool usedSingle = !usedDual && model && model->evalSidePolicy(tr, g, side, commit, solo, logits01);
    bool usedModel = usedDual || usedSingle;

    JointMove topMoves[12] = {};
    float topScores[12] = {};
    int numTop = 0;
    if (usedModel) {
        bool danger[4];
        computeShieldDanger(g, danger);
        int take = std::min(12, want + 3);
        auto insertCand = [&](const JointMove &jm, float sc) {
            for (int k = 0; k < numTop; ++k) {
                if (topMoves[k] == jm) {
                    if (sc > topScores[k]) {
                        topScores[k] = sc;
                        while (k > 0 && topScores[k - 1] < topScores[k]) {
                            std::swap(topScores[k - 1], topScores[k]);
                            std::swap(topMoves[k - 1], topMoves[k]);
                            --k;
                        }
                    }
                    return;
                }
            }
            if (numTop == take && sc <= topScores[numTop - 1]) return;
            int j = std::min(numTop, take - 1);
            while (j > 0 && topScores[j - 1] < sc) {
                topScores[j] = topScores[j - 1];
                topMoves[j] = topMoves[j - 1];
                --j;
            }
            topScores[j] = sc;
            topMoves[j] = jm;
            numTop = std::min(numTop + 1, take);
        };

        if (usedDual) {
            int pA = 2 * side, pB = 2 * side + 1;
            uint8_t mA[7], mB[7];
            legalMask7(g.pods[pA], danger[pA], mA);
            legalMask7(g.pods[pB], danger[pB], mB);
            // Exact log-softmax over the two role branches matching grouped_policy_loss
            float rMax = std::max(logits01[0], logits10[0]);
            float rDen = std::log(std::exp(logits01[0] - rMax) + std::exp(logits10[0] - rMax)) + rMax;
            float roleLogP[2] = {logits01[0] - rDen, logits10[0] - rDen};

            for (int br = 0; br < 2; ++br) {
                const float *z = (br == 0) ? &logits01[1] : &logits10[1];
                const uint8_t *m0 = (br == 0) ? mA : mB;
                const uint8_t *m1 = (br == 0) ? mB : mA;
                int brOrd[4] = {br == 0 ? pA : pB, br == 0 ? pB : pA, ord[2], ord[3]};
                float aMax = -1e30f;
                for (int i = 0; i < 49; ++i)
                    if (m0[i / 7] && m1[i % 7] && z[i] > aMax) aMax = z[i];
                float aSum = 0.0f;
                for (int i = 0; i < 49; ++i)
                    if (m0[i / 7] && m1[i % 7]) aSum += std::exp(z[i] - aMax);
                float aLogZ = aMax + std::log(std::max(1e-12f, aSum));
                for (int i = 0; i < 49; ++i) {
                    if (!m0[i / 7] || !m1[i % 7]) continue;
                    float sc = roleLogP[br] + (z[i] - aLogZ) + 0.18f * (i / 7 == 5) + 0.25f * (i % 7 == 5);
                    if (numTop == take && sc <= topScores[numTop - 1]) continue;
                    insertCand(decodeBasePair(tr, g, brOrd, i), sc);
                }
            }
        } else {
            uint8_t m0[7], m1[7];
            legalMask7(g.pods[ord[0]], danger[ord[0]], m0);
            legalMask7(g.pods[ord[1]], danger[ord[1]], m1);
            const float *z = &logits01[1];
            for (int i = 0; i < 49; ++i) {
                if (!m0[i / 7] || !m1[i % 7]) continue;
                float sc = z[i] + 0.23f * (i / 7 == 5) + 0.35f * (i % 7 == 5);
                if (numTop == take && sc <= topScores[numTop - 1]) continue;
                insertCand(decodeBasePair(tr, g, ord, i), sc);
            }
        }
        int keep = want == 1 ? 1 : (want < 4 ? want - 1 : want / 2);
        for (int i = 0; i < keep && i < numTop; ++i) {
            double fee = std::min(5.0, static_cast<double>(topScores[0] - topScores[i]));
            out.add(topMoves[i], fee, kSrcNeural);
        }
        if (out.n >= want) return out;
    }

    const int lead = ord[0], ally = ord[1], enemy = ord[2], oppSup = ord[3];
    const Pod &p = g.pods[lead];
    const Pod &u = g.pods[ally];
    const Pod &e = g.pods[enemy];
    const Pod &b = g.pods[oppSup];

    Vec2 goal = tr.cp[p.nextCp];
    Vec2 lane = tr.cp[e.nextCp];
    Vec2 home = tr.cp[u.nextCp];

    auto addPair = [&](const Move &mLead, const Move &mAlly, double fee, uint8_t src) {
        JointMove jm{};
        jm.move[lead & 1] = mLead;
        jm.move[ally & 1] = mAlly;
        out.add(jm, fee, src);
    };

    // 2. Clock-survival hard certificate (compiler/03 eq.(4)):
    // If our team clock is critically low, prioritize exact 1-turn checkpoint crossing!
    if (cfg.enableSurvival && g.timeout[side] <= 8) {
        Move saveLead{}, saveAlly{};
        bool leadCross = findExactGateCrossing1Turn(tr, p, saveLead);
        bool allyCross = findExactGateCrossing1Turn(tr, u, saveAlly);
        if (leadCross) {
            addPair(saveLead, aimToward(u, lane - podVel(u) * 1.8, MAX_THRUST),
                    g.timeout[side] <= 3 ? 0.4 : 2.2, kSrcSurvival);
        }
        if (allyCross) {
            addPair(aimToward(p, goal - podVel(p) * 1.5, MAX_THRUST), saveAlly,
                    g.timeout[side] <= 3 ? 0.4 : 2.2, kSrcSurvival);
        }
    }

    // 3. SoloReach optimal racing axis + coasting exit line
    ReachEstimate rLead = solo.reach(goal - podPos(p), podVel(p), !p.boostAvail, p.shieldCd);
    bool coast = canCoastIntoCp(tr, p, 3) && p.passedCp + 1 < tr.totalCp;
    Vec2 exitTarget = coast ? tr.cp[(p.nextCp + 1) % tr.numCp] : goal + tr.segDir[p.nextCp] * 310.0;
    Move leadRace = cfg.enableSoloReach
                        ? aimToward(p, podPos(p) + rLead.axis * 1e4, coast ? 0 : MAX_THRUST)
                        : aimToward(p, exitTarget - podVel(p) * 1.7, coast ? 0 : MAX_THRUST);
    Move leadDirect = aimToward(p, goal - podVel(p) * (normSq(goal - podPos(p) - podVel(p)) < 8e5 ? 1.0 : 2.0),
                                MAX_THRUST);

    // 4. Interception geometry (four-pod-game-theory/research/interception):
    // Keep calibrated fees (>= 2.4 unless certified high-delay kill) so neural top-K priors aren't drowned out!
    Vec2 interceptPt = normSq(podPos(e) - podPos(u)) < 21e6
                           ? podPos(e) + podVel(e) * 1.9 + normalize(lane - podPos(e)) * 250.0
                           : lane;
    Move allySupport = aimToward(u, interceptPt - podVel(u) * 1.9, MAX_THRUST);
    if (g.timeout[side] < 26 && g.timeout[side] < g.timeout[1 - side] - 3) {
        allySupport = aimToward(u, home - podVel(u) * 2.3, MAX_THRUST);
    }
    if (g.turn == 0) allySupport = aimToward(u, home, MAX_THRUST);

    if (cfg.enableIntercept && g.turn > 0) {
        if (mayCollideWithinTurn(u, e, 350.0)) {
            Move shMv = aimToward(u, podPos(e) + podVel(e), THRUST_SHIELD);
            InterceptEval evSh = evaluateInterception1Turn(u, shMv, e, lane, solo, 9);
            if (evSh.guaranteedHit || evSh.guaranteedDelay >= cfg.minGuaranteedDelay) {
                double f = (evSh.guaranteedHit && evSh.guaranteedDelay >= 3.5) ? 1.6 : 2.6;
                addPair(leadRace, shMv, f, kSrcIntercept);
            }
            Move ramMv = aimToward(u, podPos(e) + podVel(e) - podVel(u), MAX_THRUST);
            InterceptEval evRam = evaluateInterception1Turn(u, ramMv, e, lane, solo, 9);
            if (evRam.guaranteedHit || evRam.guaranteedDelay >= cfg.minGuaranteedDelay) {
                addPair(leadRace, ramMv, 2.7, kSrcIntercept);
            }
        }
        double enemyEta = solo.reach(lane - podPos(e), podVel(e), !e.boostAvail, e.shieldCd).eta;
        if (enemyEta <= 3.0 && norm(lane - podPos(u)) < 2600.0 && u.shieldCd == 0) {
            Vec2 approachDir = normalize(podPos(e) - lane);
            Vec2 brakeSpot = lane + approachDir * 330.0;
            Vec2 reqAccel = brakeSpot - podPos(u) - podVel(u);
            double reqMag = norm(reqAccel);
            int prepThrust = static_cast<int>(clampD(std::round(reqMag), 0.0, static_cast<double>(MAX_THRUST)));
            Move prepMv = aimToward(u, podPos(u) + reqAccel, prepThrust);
            addPair(leadRace, prepMv, 2.8, kSrcIntercept);
        }
    }

    // 5. Core geometric & evasion candidates (default fee = 3.0 matching v124/records.hpp!)
    bool leadDanger = mayCollideWithinTurn(p, b, 380.0) || mayCollideWithinTurn(p, e, 340.0);
    bool allyHit = mayCollideWithinTurn(u, e, 310.0);

    addPair(leadRace, allySupport, 3.0, kSrcRace);
    if (leadDanger) {
        addPair(aimToward(p, exitTarget - podVel(p) * 1.7, THRUST_SHIELD),
                allyHit ? aimToward(u, interceptPt - podVel(u) * 1.9, THRUST_SHIELD) : allySupport,
                3.0, kSrcSurvival);
    }
    if (allyHit) {
        addPair(leadDirect, aimToward(u, interceptPt - podVel(u) * 1.9, THRUST_SHIELD), 3.0, kSrcIntercept);
    }
    Vec2 left = normalize(goal - podPos(p));
    left = {left.y, -left.x};
    if (normSq(goal - podPos(p)) < 22e6) {
        addPair(aimToward(p, goal - podVel(p) * 1.5 + left * 525.0, MAX_THRUST), allySupport, 3.0, kSrcRace);
        addPair(aimToward(p, goal - podVel(p) * 1.5 - left * 525.0, MAX_THRUST), allySupport, 3.0, kSrcRace);
    }
    addPair(leadDirect, aimToward(u, home - podVel(u) * 2.3, MAX_THRUST), 3.0, kSrcRace);
    if (p.boostAvail && p.shieldCd == 0) {
        addPair(aimToward(p, goal - podVel(p), THRUST_BOOST), allySupport, 3.0, kSrcRace);
    }
    addPair(leadDirect, aimToward(u, podPos(b) + podVel(b) * 1.6 - podVel(u) * 1.6, MAX_THRUST),
            3.0, kSrcIntercept);

    // 6. Fill remaining slots with remaining neural top-K or base pairs
    if (usedModel) {
        for (int i = 0; i < numTop && out.n < want; ++i) {
            double fee = std::min(5.0, static_cast<double>(topScores[0] - topScores[i]));
            out.add(topMoves[i], fee, kSrcNeural);
        }
    }
    for (int i = 0; i < 49 && out.n < want; ++i) {
        if (!p.boostAvail && i / 7 == 6) continue;
        if (!u.boostAvail && i % 7 == 6) continue;
        out.add(decodeBasePair(tr, g, ord, i), 3.5, kSrcFallback);
    }
    out.n = std::min(out.n, want);
    return out;
}

} // namespace mpr
