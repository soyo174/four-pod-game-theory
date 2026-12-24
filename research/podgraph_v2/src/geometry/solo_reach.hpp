#pragma once
// L2 Solo Racing Reachability (adapted from experiments/v125/velocity.hpp & v125_1/planner.hpp).
// Uses the exact integer cruise velocity convex hull + 0.85 drag convolution to compute
// accurate fractional-turn ETA and optimal thrust axis without lookup-table brittleness.
#include "../core/physics.hpp"

namespace mpr {

struct HullVertex {
    int x, y, period;
};

inline constexpr HullVertex kNormalCruiseHull[] = {
    {1327, 94, 1},  {2653, 232, 2}, {7957, 782, 6}, {1326, 134, 1}, {1325, 146, 1},
    {1324, 155, 1}, {1317, 206, 1}, {1311, 240, 1}, {1303, 280, 1}, {1297, 306, 1},
    {1290, 334, 1}, {1283, 361, 1}, {1277, 381, 1}, {1250, 462, 1}, {1244, 478, 1},
    {1237, 496, 1}, {1223, 530, 1}, {1163, 650, 1}, {2312, 1326, 2},{1152, 670, 1},
    {1145, 682, 1}, {1136, 697, 1}, {1123, 717, 1}, {1083, 777, 1}, {1063, 804, 1},
    {1043, 830, 1}, {1030, 846, 1}, {1010, 870, 1},
};

inline constexpr HullVertex kBoostCruiseHull[] = {
    {1333, 32, 1},  {1332, 64, 1},  {1331, 85, 1},  {1325, 151, 1}, {1324, 161, 1},
    {1318, 204, 1}, {1317, 210, 1}, {1311, 245, 1}, {1304, 280, 1}, {1298, 306, 1},
    {1291, 334, 1}, {1285, 357, 1}, {1278, 381, 1}, {1271, 404, 1}, {1264, 425, 1},
    {1257, 445, 1}, {1251, 462, 1}, {1245, 478, 1}, {1231, 513, 1}, {1225, 527, 1},
    {1217, 545, 1}, {1199, 584, 1}, {1191, 600, 1}, {1177, 627, 1}, {1164, 651, 1},
    {1145, 684, 1}, {1137, 697, 1}, {1124, 718, 1}, {1111, 738, 1}, {1098, 757, 1},
    {1084, 777, 1}, {1064, 804, 1}, {1058, 812, 1}, {1031, 846, 1}, {1004, 878, 1},
    {986, 898, 1},  {971, 914, 1},
};

struct ReachEstimate {
    double eta = 0.0;
    Vec2 axis = {1.0, 0.0};
};

struct SoloReach {
    double coast[65] = {};
    double thrust[65] = {};
    double speed[2][1025] = {};
    mutable int cachedNumCp = 0;
    mutable int cachedTotalCp = 0;
    mutable double cachedSig = 0.0;
    mutable double segSuffix[MAX_CHECKPOINTS][32] = {};

    template <size_t N> static double hullSupport(const HullVertex (&hull)[N], Vec2 axis) {
        double m = 0.0;
        for (const auto &v : hull) {
            double s = (v.x * axis.x + v.y * axis.y) / static_cast<double>(v.period);
            if (s > m) m = s;
        }
        return m;
    }

    SoloReach() {
        for (int k = 1; k <= 64; ++k) {
            coast[k] = 1.0 + 0.85 * coast[k - 1];
            thrust[k] = thrust[k - 1] + 200.0 * coast[k];
        }
        for (int k = 0; k <= 1024; ++k) {
            Vec2 n = normalize(Vec2{1024.0, static_cast<double>(k)});
            speed[0][k] = hullSupport(kNormalCruiseHull, n);
            speed[1][k] = hullSupport(kBoostCruiseHull, n);
        }
    }

    void ensureTrackCache(const Track &tr) const {
        double sig = tr.cpX[0] * 1.31 + tr.cpY[0] * 7.13 + tr.cpX[tr.numCp - 1] * 3.7 +
                     tr.cpY[tr.numCp - 1] * 11.3;
        if (cachedNumCp == tr.numCp && cachedTotalCp == tr.totalCp && cachedSig == sig) return;
        double segCost[MAX_CHECKPOINTS] = {};
        for (int i = 0; i < tr.numCp; ++i) {
            int nxt = (i + 1) % tr.numCp;
            Vec2 seg = tr.cp[nxt] - tr.cp[i];
            segCost[i] = reach(seg, {0.0, 0.0}, false, 0).eta + 1.2 * tr.turnSharpness[nxt];
        }
        for (int start = 0; start < tr.numCp; ++start) {
            segSuffix[start][0] = 0.0;
            segSuffix[start][1] = 0.0;
            double acc = 0.0;
            for (int r = 2; r < 32; ++r) {
                int idx = (start + r - 2) % tr.numCp;
                acc += segCost[idx];
                segSuffix[start][r] = acc;
            }
        }
        cachedNumCp = tr.numCp;
        cachedTotalCp = tr.totalCp;
        cachedSig = sig;
    }

    double cruiseProjection(Vec2 q, bool high) const {
        double x = std::fabs(q.x), y = std::fabs(q.y);
        double mx = std::max({x, y, 1.0});
        int idx = static_cast<int>(1024.0 * std::min(x, y) / mx + 0.5);
        idx = std::clamp(idx, 0, 1024);
        return speed[high ? 1 : 0][idx];
    }

    // Fractional-turn reachability to a checkpoint disk of radius R=600 from relative vector q=cp-pos.
    // Uses squared-distance screening in the loop (zero sqrt until exact crossing turn k!).
    ReachEstimate reach(Vec2 q, Vec2 v, bool high, int shieldCd = 0) const {
        const double scale = cruiseProjection(q, high) * (0.15 / 200.0);
        double qSq = normSq(q);
        if (qSq <= CP_RADIUS * CP_RADIUS) return {0.0, normalize(q)};
        Vec2 prevDelta = q;
        for (int k = 1; k <= 48; ++k) {
            Vec2 delta = q - v * coast[k];
            int effK = k > shieldCd ? (k - shieldCd) : 0;
            double rad = CP_RADIUS + thrust[effK] * scale;
            double distSq = normSq(delta);
            if (distSq <= rad * rad) {
                double dist = std::sqrt(distSq);
                double gap = dist - rad;
                int prevEffK = (k - 1) > shieldCd ? (k - 1 - shieldCd) : 0;
                double prevRad = CP_RADIUS + thrust[prevEffK] * scale;
                double prev = std::sqrt(normSq(prevDelta)) - prevRad;
                double f = prev / std::max(0.001, prev - gap);
                Vec2 axis = q - v * (coast[k - 1] + f * (coast[k] - coast[k - 1]));
                return {k - 1 + f, normalize(axis)};
            }
            prevDelta = delta;
        }
        double lastRad = CP_RADIUS + thrust[48 > shieldCd ? (48 - shieldCd) : 0] * scale;
        double prev = std::max(0.0, std::sqrt(normSq(prevDelta)) - lastRad);
        return {48.0 + prev / 1327.0, normalize(prevDelta)};
    }

    // Continuous total remaining turns across all remaining checkpoints (pure, permutation-invariant).
    double totalRemainingTurns(const Track &tr, const Pod &p, ReachEstimate *outCur = nullptr) const {
        int remCp = tr.totalCp - p.passedCp;
        if (remCp <= 0) {
            if (outCur) *outCur = {0.0, {1.0, 0.0}};
            return 0.0;
        }
        ensureTrackCache(tr);
        Vec2 q = tr.cp[p.nextCp] - podPos(p);
        ReachEstimate cur = reach(q, podVel(p), !p.boostAvail, p.shieldCd);
        if (outCur) *outCur = cur;

        // Heading alignment penalty for immediate gate
        Vec2 hVec = p.angleDeg >= 0.0 ? Vec2{fastCos(p.angleRad), fastSin(p.angleRad)} : cur.axis;
        double align = 1.0 - dot(hVec, cur.axis);
        double total = cur.eta + std::min(1.0, 0.28 * cur.eta) * 1.45 * align;

        // O(1) precomputed multi-gate suffix (bit-exact with per-segment cruise hull sum)
        int remClamped = std::min(remCp, 31);
        total += segSuffix[p.nextCp][remClamped];
        if (p.boostAvail) total = std::max(0.0, total - 1.5);
        return total;
    }
};

} // namespace mpr
