// Comprehensive Verification Suite for F:/MPR/src (L1 + L2 + L3 + L4)
#include "../proposer/podgraph_v2_backend.hpp"
#include "../solver/engine.hpp"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>

using namespace mpr;

static Track makeSampleTrack() {
    Track tr;
    int coords[] = {3500, 4500, 11500, 2200, 12800, 7200, 5200, 7400};
    tr.init(3, 4, coords);
    return tr;
}

static void testPreparedMatchesApplyMoves() {
    Track tr = makeSampleTrack();
    std::mt19937 rng(20261224);
    std::uniform_real_distribution<double> ux(1000.0, 14000.0), uy(1000.0, 8000.0);
    std::uniform_real_distribution<double> uv(-700.0, 700.0), ua(0.0, 359.0);
    std::uniform_int_distribution<int> ut(0, 6);

    int collidedTurns = 0, freeTurns = 0;
    for (int trial = 0; trial < 500; ++trial) {
        GameState g{};
        g.turn = trial % 100;
        for (int k = 0; k < 4; ++k) {
            Pod &p = g.pods[k];
            // Place pods near each other half the time to force real collisions
            if (trial % 2 == 0) {
                p.x = std::floor(6000.0 + (ux(rng) - 7500.0) * 0.18);
                p.y = std::floor(4500.0 + (uy(rng) - 4500.0) * 0.18);
            } else {
                p.x = std::floor(ux(rng));
                p.y = std::floor(uy(rng));
            }
            p.vx = std::floor(uv(rng));
            p.vy = std::floor(uv(rng));
            setAngleDeg(p, std::floor(ua(rng)));
            p.nextCp = (trial + k) % tr.numCp;
            p.passedCp = (trial % 10);
            p.shieldCd = (trial + k) % 4 == 0 ? 2 : 0;
            p.boostAvail = (k % 2 == 0);
        }
        Move mv[4];
        for (int k = 0; k < 4; ++k) {
            int mode = ut(rng);
            int thr = mode == 0 ? THRUST_SHIELD : (mode == 1 ? THRUST_BOOST : (mode * 40));
            mv[k] = {std::floor(ux(rng)), std::floor(uy(rng)), thr};
        }
        int xorOrd = (trial % 3 == 0) ? 2 : 0;

        GameState gDirect = g;
        bool t1 = gDirect.applyMoves(tr, mv, xorOrd);

        PreparedPod pp[4];
        for (int k = 0; k < 4; ++k) pp[k] = preparePod(tr, g.pods[k], mv[k]);
        GameState gPrep;
        bool t2 = stepFromPrepared(tr, g, pp[0], pp[1], pp[2], pp[3], gPrep, xorOrd);

        assert(t1 == t2);
        assert(gDirect.terminal == gPrep.terminal);
        assert(gDirect.winner == gPrep.winner);
        assert(gDirect.collisions == gPrep.collisions);
        assert(gDirect.timeout[0] == gPrep.timeout[0] && gDirect.timeout[1] == gPrep.timeout[1]);
        for (int k = 0; k < 4; ++k) {
            assert(gDirect.pods[k].x == gPrep.pods[k].x);
            assert(gDirect.pods[k].y == gPrep.pods[k].y);
            assert(gDirect.pods[k].vx == gPrep.pods[k].vx);
            assert(gDirect.pods[k].vy == gPrep.pods[k].vy);
            assert(gDirect.pods[k].nextCp == gPrep.pods[k].nextCp);
            assert(gDirect.pods[k].passedCp == gPrep.pods[k].passedCp);
            assert(gDirect.pods[k].shieldCd == gPrep.pods[k].shieldCd);
            assert(gDirect.pods[k].boostAvail == gPrep.pods[k].boostAvail);
        }
        if (gDirect.collisions > 0)
            ++collidedTurns;
        else
            ++freeTurns;
    }
    std::printf("[PASS] L1 Physics & stepFromPrepared: 500/500 bit-exact (collided=%d, free=%d)\n",
                collidedTurns, freeTurns);
}

static void testInterceptionAndPreimage() {
    SoloReach solo;

    // 1. Oblique interception trial from four-pod-game-theory/research/interception/velocity/README.md
    Pod B{};
    B.x = -1700.0; B.y = 0.0; B.vx = 800.0; B.vy = 0.0;
    setAngleDeg(B, 0.0);
    B.boostAvail = false; B.shieldCd = 0;

    Pod A{};
    A.x = -330.0; A.y = 200.0; A.vx = -122.0; A.vy = -182.0;
    setAngleDeg(A, 236.0);
    A.boostAvail = false; A.shieldCd = 0;

    Move shieldA = {0.0, 0.0, THRUST_SHIELD};
    InterceptEval ev = evaluateInterception1Turn(A, shieldA, B, {0.0, 0.0}, solo, 10);
    assert(ev.guaranteedHit);
    assert(ev.mustHitMargin < -100.0);
    assert(ev.guaranteedDelay > 5.0);
    std::printf("[PASS] L2 Oblique interception: mustHitMargin=%.2f, arrivalLB=%.3f, delayLB=%.3f\n",
                ev.mustHitMargin, ev.minArrivalTurns, ev.guaranteedDelay);

    // 2. 9-cell integer preimage from four-pod-game-theory/research/interception/reverse/README.md Example 2
    Pod startA{};
    startA.x = 7875.0; startA.y = 5007.0; startA.vx = 0.0; startA.vy = 0.0;
    setAngleDeg(startA, 236.0);
    startA.boostAvail = false; startA.shieldCd = 0;

    auto plans = solveTwoStepPreimage(startA, 7670, 4700, -122, -182);
    assert(plans.size() == 2);
    bool found1 = false, found2 = false;
    for (const auto &pl : plans) {
        if (static_cast<int>(pl.step1.targetX) == 7814 && static_cast<int>(pl.step1.targetY) == 4915 &&
            pl.step1.thrust == 110 && static_cast<int>(pl.step2.targetX) == 7721 &&
            static_cast<int>(pl.step2.targetY) == 4777 && pl.step2.thrust == 166) {
            found1 = true;
        }
        if (static_cast<int>(pl.step1.targetX) == 7814 && static_cast<int>(pl.step1.targetY) == 4914 &&
            pl.step1.thrust == 111 && static_cast<int>(pl.step2.targetX) == 7721 &&
            static_cast<int>(pl.step2.targetY) == 4778 && pl.step2.thrust == 165) {
            found2 = true;
        }
    }
    assert(found1 && found2);
    std::printf("[PASS] L2 9-cell integer preimage: recovered both exact reverse/plans.json sequences!\n");

    // 3. 1-turn clock survival exact integer crossing from compiler/03-physics.md §4
    Track tr;
    int coords[] = {6000, 1500, 12000, 7500};
    tr.init(3, 2, coords);
    Pod a1{};
    a1.x = 5000.0; a1.y = 1500.0; a1.vx = 300.0; a1.vy = 0.0;
    setAngleDeg(a1, 0.0);
    a1.nextCp = 0; a1.passedCp = 0; a1.boostAvail = false; a1.shieldCd = 0;
    Move saveMv{};
    assert(findExactGateCrossing1Turn(tr, a1, saveMv));
    assert(saveMv.thrust == 100);
    std::printf("[PASS] L2 1-turn exact gate survival: found exact thrust=%d\n", saveMv.thrust);
}

static void testFeaturesAndPodGraphSymmetry() {
    Track tr = makeSampleTrack();
    SoloReach solo;
    GameState g{};
    g.turn = 42;
    g.timeout[0] = 73; g.timeout[1] = 88;
    g.teamPassed[0] = 5; g.teamPassed[1] = 4;

    g.pods[0] = {4200, 4100, 450, -120, 345.0, 1, 3, 0, false, true, 345.0 * DEG_TO_RAD};
    g.pods[1] = {8900, 3100, -210, 310, 125.0, 2, 2, 1, false, false, 125.0 * DEG_TO_RAD};
    g.pods[2] = {10400, 2600, 390, 280, 36.0, 2, 3, 0, false, true, 36.0 * DEG_TO_RAD};
    g.pods[3] = {5100, 4900, -180, -340, 242.0, 1, 1, 2, false, false, 242.0 * DEG_TO_RAD};

    TeamCommitment commit;
    commit.pod[0] = {1.0f, 0.0f, 5, {11500.0, 2200.0}, true};
    commit.pod[1] = {0.0f, 1.0f, 3, {10400.0, 2600.0}, true};

    // 1. Test exact mirror reflection equivariance on X_pod[4,64] and X_pair[12,32]
    float xPod1[4][V2_POD_DIM], xPair1[V2_NUM_PAIRS][V2_PAIR_DIM];
    extractFeaturesV2(tr, g, commit, solo, xPod1, xPair1);
    mirrorFeaturesV2(xPod1, xPair1);

    Track trMir;
    int mCoords[8];
    for (int i = 0; i < 4; ++i) {
        mCoords[2 * i] = tr.cpX[i];
        mCoords[2 * i + 1] = -tr.cpY[i];
    }
    trMir.init(3, 4, mCoords);
    GameState gMir = g;
    TeamCommitment cMir = commit;
    for (int i = 0; i < 4; ++i) {
        gMir.pods[i].y = -g.pods[i].y;
        gMir.pods[i].vy = -g.pods[i].vy;
        double negRad = wrapPi(-g.pods[i].angleRad);
        gMir.pods[i].angleRad = negRad;
        gMir.pods[i].angleDeg = radToDeg360(negRad);
        cMir.pod[i].goalWorld.y = -commit.pod[i].goalWorld.y;
    }
    float xPod2[4][V2_POD_DIM], xPair2[V2_NUM_PAIRS][V2_PAIR_DIM];
    extractFeaturesV2(trMir, gMir, cMir, solo, xPod2, xPair2);

    float maxPodErr = 0.0f, maxPairErr = 0.0f;
    for (int i = 0; i < 4; ++i)
        for (int k = 0; k < V2_POD_DIM; ++k)
            maxPodErr = std::max(maxPodErr, std::fabs(xPod1[i][k] - xPod2[i][k]));
    for (int e = 0; e < V2_NUM_PAIRS; ++e)
        for (int k = 0; k < V2_PAIR_DIM; ++k)
            maxPairErr = std::max(maxPairErr, std::fabs(xPair1[e][k] - xPair2[e][k]));
    assert(maxPodErr < 1e-4f);
    assert(maxPairErr < 1e-4f);
    std::printf("[PASS] L2 features_v2 mirror equivariance: maxPodErr=%.2e, maxPairErr=%.2e\n",
                maxPodErr, maxPairErr);

    // 2. Test PodGraph-v2 Std (96/32/2) & Fast (64/32/2): exact param count + team anti-symmetry + pod-swap invariance
    auto fillRand = [](PodGraphV2Backend &net) {
        std::mt19937 rng(1222);
        std::normal_distribution<float> nd(0.0f, 0.08f);
        auto fillL = [&](LinearF32 &L) {
            for (float &v : L.w) v = nd(rng);
            for (float &v : L.b) v = nd(rng);
        };
        fillL(net.linPod); fillL(net.linPair); fillL(net.linTeam); fillL(net.linVal);
        for (auto &L : net.linMate) fillL(L);
        for (auto &L : net.linOpp) fillL(L);
        for (float &v : net.valW) v = nd(rng);
        for (float &v : net.valD) v = nd(rng);
        net.valBiasW = nd(rng); net.valBiasD = nd(rng); net.valProgSkip = 0.15f;
        fillL(net.linIntent); fillL(net.linPlan1); fillL(net.linPlan2);
        fillL(net.linPol1); fillL(net.linPol2);
        fillL(net.linQuery); fillL(net.linAct1); fillL(net.linAct2); fillL(net.linSyn);
    };

    for (bool fast : {true, false}) {
        PodGraphV2Backend net;
        PodGraphV2Config cfg;
        if (fast) {
            cfg.H = 64; cfg.polHidden = 64;
        }
        net.allocate(cfg);
        fillRand(net);

        TeamCommitment noCommit;
        ModelEval evOrig{};
        net.evalFull(tr, g, noCommit, solo, evOrig);
        assert(std::fabs(evOrig.value[0] + evOrig.value[1]) < 1e-6f);

        // Team swap {0,1} <-> {2,3}
        GameState gSwapT = g;
        std::swap(gSwapT.pods[0], gSwapT.pods[2]);
        std::swap(gSwapT.pods[1], gSwapT.pods[3]);
        std::swap(gSwapT.timeout[0], gSwapT.timeout[1]);
        std::swap(gSwapT.teamPassed[0], gSwapT.teamPassed[1]);
        float vSwapT = net.evalValue(tr, gSwapT, noCommit, solo);
        assert(std::fabs(vSwapT + evOrig.value[0]) < 1e-5f);

        // Within-team pod swap {0 <-> 1}
        GameState gSwapP = g;
        std::swap(gSwapP.pods[0], gSwapP.pods[1]);
        float vSwapP = net.evalValue(tr, gSwapP, noCommit, solo);
        assert(std::fabs(vSwapP - evOrig.value[0]) < 1e-5f);

        // Track B Action Scorer smoke check
        ActionFeat a0{}, a1{};
        a0.v[0] = 1.0f; a0.v[2] = 1.0f;
        a1.v[0] = 0.9f; a1.v[4] = 1.0f;
        float sc = net.scoreCandidate(evOrig, 0, a0, a1);
        assert(std::isfinite(sc));

        std::printf("[PASS] L3 PodGraph-v2 (%s): params=%zu, v=%.5f, teamSwapErr=%.2e, podSwapErr=%.2e, scorer=%.4f\n",
                    fast ? "Fast 64/32/2" : "Std  96/32/2", net.parameterCount(), evOrig.value[0],
                    std::fabs(vSwapT + evOrig.value[0]), std::fabs(vSwapP - evOrig.value[0]), sc);
    }
}

static void testSolverEndToEnd() {
    int coords[] = {3500, 4500, 11500, 2200, 12800, 7200, 5200, 7400};
    Context ctx;
    ctx.initMatch(3, 4, coords);
    int raw[4][6] = {
        {4200, 4100, 450, -120, 345, 1},
        {8900, 3100, -210, 310, 125, 2},
        {10400, 2600, 390, 280, 36, 2},
        {5100, 4900, -180, -340, 242, 1},
    };
    ctx.setTurnInput(1, raw, nowNs());
    ctx.reconcileTurn(1);

    SoloReach solo;
    GeometricModel model;
    SolverEngine engine;

    // 1. Two-stage Scout + Growing
    {
        SolverConfig cfg;
        cfg.fixedWork = 96;
        cfg.useScout = true;
        Forecast fc{};
        JointMove jm = engine.decide(ctx, solo, model, cfg, fc);
        assert(fc.n > 0);
        assert(fc.r.lo <= fc.r.value + 1e-6 && fc.r.value <= fc.r.hi + 1e-6);
        assert(ctx.commitment.pod[0].valid && ctx.commitment.pod[1].valid);
        double sumP = 0.0;
        for (int i = 0; i < fc.n; ++i) sumP += fc.p[i];
        assert(std::fabs(sumP - 1.0) < 1e-5);
        std::printf("[PASS] L4 Scout+Growing: n=%d depth=%d scout=%d leaves=%d [lo=%.4f <= val=%.4f <= hi=%.4f] cmd0=(%.0f,%.0f,%d)\n",
                    fc.n, fc.depth, fc.scoutIters, fc.leaves, fc.r.lo, fc.r.value, fc.r.hi,
                    jm.move[0].targetX, jm.move[0].targetY, jm.move[0].thrust);
    }

    // 2. Duel 1-ply fallback certification
    {
        SolverConfig cfg;
        Forecast fc{};
        engine.solveDuelFallback(ctx, solo, model, cfg, fc);
        assert(fc.usedDuelFallback);
        assert(fc.r.lo <= fc.r.hi + 1e-6);
        std::printf("[PASS] L4 Duel 1-ply fallback: n=%d [lo=%.4f <= hi=%.4f]\n",
                    fc.n, fc.r.lo, fc.r.hi);
    }

    // 3. 2-turn collision-free public-win certificate (positive + enemy-interference rejection)
    {
        auto mkP = [](double x, double y, double vx, double vy, double deg, int ncp, int pcp) {
            Pod p{};
            p.x = x; p.y = y; p.vx = vx; p.vy = vy;
            p.angleDeg = deg; p.angleRad = deg * DEG_TO_RAD;
            p.nextCp = ncp; p.passedCp = pcp;
            return p;
        };
        Context c2;
        c2.initMatch(1, 2, coords);
        c2.state.turn = 25;
        c2.state.pods[0] = mkP(10100, 2200, 350, 0, 0.0, 1, 1); // 1400 from (11500,2200), crosses in 2 turns
        c2.state.pods[1] = mkP(3500, 4500, 0, 0, 0.0, 0, 0);
        c2.state.pods[2] = mkP(2000, 8000, 0, 0, 0.0, 0, 0);
        c2.state.pods[3] = mkP(2000, 7000, 0, 0, 0.0, 0, 0);
        c2.podInput[0][4] = 0; c2.podInput[1][4] = 0;
        JointMove jm{};
        assert(!cleanFinish(c2, jm));        // cannot cross in 1 turn (350+200+600=1150 < 1400)
        assert(cleanFinish2Turn(c2, jm));    // guaranteed 2-turn collision-free win!
        // Now move enemy close enough to threaten collision -> must reject!
        c2.state.pods[2] = mkP(11200, 2400, -200, 0, 180.0, 0, 0);
        assert(!cleanFinish2Turn(c2, jm));
        std::printf("[PASS] L2 2-turn public-win certificate: certified clean 2-turn win & rejected threatened line\n");
    }
}

int main() {
    testPreparedMatchesApplyMoves();
    testInterceptionAndPreimage();
    testFeaturesAndPodGraphSymmetry();
    testSolverEndToEnd();
    std::puts("=== ALL F:\\MPR\\src VERIFICATION TESTS PASSED ===");
    return 0;
}
