#pragma once
// L3 Unified Action Menu & Base-Action Decoder.
// Holds deduplicated joint commands with provenance tags so neural priors, solo racing,
// interception geometry, and survival certificates compose cleanly in one slot table.
#include "../core/contact.hpp"

namespace mpr {

constexpr int kMenuCapacity = 16;

enum MoveSource : uint8_t {
    kSrcNeural = 0,
    kSrcRace = 1,
    kSrcIntercept = 2,
    kSrcSurvival = 3,
    kSrcScout = 4,
    kSrcFallback = 5,
};

struct Menu {
    JointMove item[kMenuCapacity];
    double fee[kMenuCapacity] = {};
    int origin[kMenuCapacity] = {};
    uint8_t source[kMenuCapacity] = {};
    int n = 0;

    bool add(const JointMove &j, double cost = 3.0, uint8_t src = kSrcFallback, int orig = 0) {
        if (n >= kMenuCapacity) return false;
        for (int i = 0; i < n; ++i) {
            if (item[i] == j) {
                if (cost < fee[i]) {
                    fee[i] = cost;
                    source[i] = src;
                    if (orig) origin[i] = orig;
                }
                return false;
            }
        }
        item[n] = j;
        fee[n] = cost;
        source[n] = src;
        origin[n] = orig;
        ++n;
        return true;
    }
};

// Standard 7-action alphabet mapping (retained for Track A discrete cold-start & V118 compatibility).
inline constexpr int kPolicyToPodAct[7] = {0, 1, 2, 3, 5, 6, 7};
inline constexpr int kMirrorPodAct[7] = {2, 1, 0, 4, 3, 5, 6};

inline double racerAimHeadingDelta(const Track &tr, const Pod &p, double heading, bool freeTurn) {
    int remCp = tr.totalCp - p.passedCp;
    bool earlyTurn = remCp > 1 && canCoastIntoCp(tr, p, 5);
    int tgtIdx = earlyTurn ? (p.nextCp + 1) % tr.numCp : p.nextCp;
    Vec2 aim = tr.cp[tgtIdx] + tr.segDir[tgtIdx] * (remCp == 1 && !earlyTurn ? 0.0 : 320.0) -
               podPos(p) - podVel(p) * 1.1;
    double delta = wrapPi(fastAtan2(aim.y, aim.x) - heading);
    return freeTurn ? delta : clampD(delta, -MAX_TURN_RAD, MAX_TURN_RAD);
}

inline double blockerAimHeadingDelta(const Track &tr, const Pod &blocker, const Pod &enemy,
                                     double heading, bool freeTurn) {
    Vec2 enemyCp = tr.cp[enemy.nextCp];
    Vec2 ePos = podPos(enemy);
    Vec2 bPos = podPos(blocker);
    Vec2 aim = (normSq(ePos - bPos) < 2200.0 * 2200.0
                    ? ePos + podVel(enemy) * 1.2 + normalize(enemyCp - ePos) * 200.0
                    : enemyCp) -
               bPos - podVel(blocker);
    double delta = wrapPi(fastAtan2(aim.y, aim.x) - heading);
    return freeTurn ? delta : clampD(delta, -MAX_TURN_RAD, MAX_TURN_RAD);
}

inline int basePodAction(const Track &tr, const GameState &g, int podIdx, int rivalIdx, bool isLead,
                         int act, double &outHeading) {
    const Pod &p = g.pods[podIdx];
    bool freeTurn = p.angleDeg < 0.0;
    double baseH = freeTurn ? fastAtan2(tr.cp[p.nextCp].y - p.y, tr.cp[p.nextCp].x - p.x) : p.angleRad;
    double delta = 0.0;
    constexpr double kNormalTurn[6] = {-MAX_TURN_RAD, 0.0, MAX_TURN_RAD,
                                       -MAX_TURN_RAD, 0.0, MAX_TURN_RAD};
    constexpr double kFirstTurn[6] = {-28.0 * DEG_TO_RAD, 0.0, 28.0 * DEG_TO_RAD,
                                      -60.0 * DEG_TO_RAD, 0.0, 60.0 * DEG_TO_RAD};
    int thrust = 0;
    if (act >= 0 && act < 6) {
        delta = freeTurn ? kFirstTurn[act] : kNormalTurn[act];
        thrust = (freeTurn ? act != 4 : act < 3) ? (p.shieldCd > 0 ? 0 : MAX_THRUST) : 0;
    } else if (act == 6 || act == 7) {
        delta = isLead ? racerAimHeadingDelta(tr, p, baseH, freeTurn)
                       : blockerAimHeadingDelta(tr, p, g.pods[rivalIdx], baseH, freeTurn);
        thrust = (act == 6) ? THRUST_SHIELD : THRUST_BOOST;
    } else {
        thrust = p.shieldCd > 0 ? 0 : MAX_THRUST;
    }
    outHeading = wrapPi(baseH + delta);
    return thrust;
}

inline void legalMask7(const Pod &p, bool shieldDanger, uint8_t mask[7]) {
    uint8_t canAct = p.shieldCd == 0 ? 1 : 0;
    mask[0] = mask[1] = mask[2] = 1;
    mask[3] = mask[4] = canAct;
    mask[5] = shieldDanger ? 1 : 0;
    mask[6] = (p.boostAvail && canAct) ? 1 : 0;
}

inline JointMove decodeBasePair(const Track &tr, const GameState &g, const int ord[4], int code) {
    JointMove m{};
    for (int a = 0; a < 2; ++a) {
        int i = ord[a];
        double h = 0.0;
        int thrust = basePodAction(tr, g, i, ord[2], a == 0, kPolicyToPodAct[a ? code % 7 : code / 7], h);
        m.move[i & 1] = makeAimMove(g.pods[i], h, thrust);
    }
    return m;
}

} // namespace mpr
