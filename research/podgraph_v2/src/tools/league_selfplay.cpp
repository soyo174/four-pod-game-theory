// Phase-2 Multi-Threaded League Self-Play & Exploiter Collector -> Direct `.prepv2h` FP16 Chunks.
// Supports the 3-role AlphaStar/PSRO League architecture:
//   - Main vs Main (symmetric self-play: balanced Value + Policy + Plan_GT supervision)
//   - Exploiter vs Frozen Main (--exploiter-a / --exploiter-b: aggressive interception/gate-camping proposer bias)
//   - Main vs Historical / V118 sparring (anti-forgetting & blind-spot closing)
// Directly emits exact 1,592-byte `PV2H` records readable by src/train/train_podgraph_v2.py.
#include "../geometry/features_v2.hpp"
#include "../proposer/podgraph_v2_avx2.hpp"
#if __has_include("../proposer/v118_backend.hpp")
#include "../proposer/v118_backend.hpp"
#define MPR_HAS_V118_BACKEND 1
#else
#define MPR_HAS_V118_BACKEND 0
#endif
#include "../solver/engine.hpp"
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

using namespace mpr;

namespace {

static inline uint16_t f32ToF16(float x) {
    uint32_t f;
    std::memcpy(&f, &x, 4);
    uint32_t sign = (f >> 16) & 0x8000u;
    int exp = static_cast<int>((f >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = f & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x1000u) >> 13));
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x1000u) >> 13));
}

constexpr int kMaxSparsePi = 24;

#pragma pack(push, 1)
struct SampleV2H {
    uint32_t gameId;
    uint16_t turn;
    uint8_t split;
    uint8_t side;
    uint8_t isFull;
    uint8_t wdlClass;
    uint8_t piValid;
    uint8_t hasPlanGt;
    float qRoot;
    uint16_t xPod[4][V2_POD_DIM];
    uint16_t xPair[V2_NUM_PAIRS][V2_PAIR_DIM];
    int8_t slotGroup[98];
    uint8_t nPi;
    uint8_t piIdx[kMaxSparsePi];
    uint16_t piVal[kMaxSparsePi];
    uint16_t planGt[4][12];
    uint16_t auxGt[12];
    uint16_t auxValid;
    uint8_t pad[3];
};
#pragma pack(pop)
static_assert(sizeof(SampleV2H) == 1592, "Expected 1592 bytes matching PV2H");

struct CmdKey {
    int32_t tx0, ty0, th0, tx1, ty1, th1;
    bool operator<(const CmdKey &o) const {
        return std::tie(tx0, ty0, th0, tx1, ty1, th1) <
               std::tie(o.tx0, o.ty0, o.th0, o.tx1, o.ty1, o.th1);
    }
};

static CmdKey toCmdKey(const JointMove &jm) {
    return {static_cast<int32_t>(jm.move[0].targetX), static_cast<int32_t>(jm.move[0].targetY),
            jm.move[0].thrust, static_cast<int32_t>(jm.move[1].targetX),
            static_cast<int32_t>(jm.move[1].targetY), jm.move[1].thrust};
}

static CmdKey decodeEntityKey(const Track &tr, const GameState &g, int leadPod, int supPod,
                              int rivalLead, int rIdx, int sIdx) {
    double hL = 0.0, hS = 0.0;
    int thL = basePodAction(tr, g, leadPod, rivalLead, true, kPolicyToPodAct[rIdx], hL);
    int thS = basePodAction(tr, g, supPod, rivalLead, false, kPolicyToPodAct[sIdx], hS);
    Move mL = makeAimMove(g.pods[leadPod], hL, thL);
    Move mS = makeAimMove(g.pods[supPod], hS, thS);
    Move m0 = (leadPod == 0) ? mL : mS;
    Move m1 = (leadPod == 0) ? mS : mL;
    return {static_cast<int32_t>(m0.targetX), static_cast<int32_t>(m0.targetY), m0.thrust,
            static_cast<int32_t>(m1.targetX), static_cast<int32_t>(m1.targetY), m1.thrust};
}

struct TurnRecord {
    GameState refState;        // Ground-truth referee state BEFORE turn moves
    GameState viewState[2];    // Side-normalized belief state (own pods = 0..1, opp = 2..3)
    TeamCommitment commit[2];
    Forecast fc[2];
    uint16_t colMask = 0;      // Which of the 6 pod pairs collided during this turn
    uint8_t slowMask = 0;      // Which pods lost speed >= 150 during collision
};

// Generate valid CodinGame-style random map (3-6 checkpoints, min spacing >= 2200, inside [1000..15000]x[1000..8000])
static void generateRandomMap(std::mt19937_64 &rng, int &laps, int &numCp, int coords[MAX_CHECKPOINTS * 2],
                              GameState &initState) {
    laps = 3;
    numCp = 3 + static_cast<int>(rng() % 4); // 3..6 checkpoints
    std::uniform_int_distribution<int> rx(1200, 14800), ry(1200, 7800);
    for (int i = 0; i < numCp; ++i) {
        for (int tries = 0; tries < 200; ++tries) {
            int x = rx(rng), y = ry(rng);
            bool ok = true;
            for (int j = 0; j < i; ++j) {
                double dx = x - coords[2 * j], dy = y - coords[2 * j + 1];
                if (dx * dx + dy * dy < 2400.0 * 2400.0) { ok = false; break; }
            }
            if (ok || tries == 199) {
                coords[2 * i] = x;
                coords[2 * i + 1] = y;
                break;
            }
        }
    }
    // Spawn 4 pods along perpendicular line at cp0 facing cp1 (CodinGame standard start formation)
    Vec2 c0{static_cast<double>(coords[0]), static_cast<double>(coords[1])};
    Vec2 c1{static_cast<double>(coords[2]), static_cast<double>(coords[3])};
    Vec2 dir = normalize(c1 - c0);
    Vec2 perp{-dir.y, dir.x};
    constexpr double kOffsets[4] = {-1500.0, 500.0, -500.0, 1500.0};
    initState = {};
    initState.turn = 0;
    initState.timeout[0] = initState.timeout[1] = 100;
    for (int k = 0; k < 4; ++k) {
        Pod &p = initState.pods[k];
        Vec2 pos = c0 + perp * kOffsets[k];
        p.x = std::floor(pos.x + 0.5);
        p.y = std::floor(pos.y + 0.5);
        p.vx = p.vy = 0.0;
        p.angleDeg = -1.0;
        p.angleRad = 0.0;
        p.nextCp = 1;
        p.passedCp = 0;
        p.shieldCd = 0;
        p.boostAvail = true;
    }
}

static GameState swapPerspective(const GameState &g) {
    GameState s = g;
    std::swap(s.pods[0], s.pods[2]);
    std::swap(s.pods[1], s.pods[3]);
    std::swap(s.timeout[0], s.timeout[1]);
    std::swap(s.teamPassed[0], s.teamPassed[1]);
    return s;
}

static void stateToRawInput(const GameState &g, int raw[4][6]) {
    for (int k = 0; k < 4; ++k) {
        const Pod &p = g.pods[k];
        raw[k][0] = static_cast<int>(p.x);
        raw[k][1] = static_cast<int>(p.y);
        raw[k][2] = static_cast<int>(p.vx);
        raw[k][3] = static_cast<int>(p.vy);
        raw[k][4] = p.angleDeg < 0.0 ? -1 : static_cast<int>(std::floor(p.angleDeg + 0.5));
        raw[k][5] = p.nextCp;
    }
}

static std::unique_ptr<IModel> loadModelSpec(const std::string &spec) {
    if (spec == "v118") {
#if MPR_HAS_V118_BACKEND
        auto m = std::make_unique<V118Backend>();
        if (!m->init()) { std::fprintf(stderr, "Failed to init V118\n"); std::exit(2); }
        return m;
#else
        std::fprintf(stderr, "V118Backend is not bundled in this standalone repository; use geom or pgv2q:<path>.\n");
        std::exit(2);
#endif
    }
    if (spec == "geom") {
        return std::make_unique<GeometricModel>();
    }
    if (spec.rfind("pgv2q:", 0) == 0) {
        auto m = std::make_unique<PodGraphV2Avx2Backend>();
        std::string path = spec.substr(6);
        if (!m->loadBinary(path.c_str())) {
            std::fprintf(stderr, "Failed to load pgv2q: %s\n", path.c_str());
            std::exit(2);
        }
        return m;
    }
    std::fprintf(stderr, "Unknown model spec: %s (expected v118 | geom | pgv2q:<path>)\n", spec.c_str());
    std::exit(2);
}

static bool pairHitInMask(uint16_t mask, int a, int b) {
    if (a > b) std::swap(a, b);
    int bit = (a == 0) ? (b - 1) : ((a == 1) ? (b + 1) : 5);
    return ((mask >> bit) & 1u) != 0;
}

static void computePlanGtFromRecords(const Track &tr, const std::vector<TurnRecord> &recs, int tIdx,
                                     int side, const GameState &gCur, float planGt[4][12]) {
    std::memset(planGt, 0, sizeof(float) * 48);
    const int nT = static_cast<int>(recs.size());
    const int t4 = std::min(nT - 1, tIdx + 4);
    const int t8End = std::min(nT - 1, tIdx + 8);
    const int t15End = std::min(nT - 1, tIdx + 15);
    auto mapPod = [side](int localIdx) { return side == 0 ? localIdx : (localIdx ^ 2); };

    int firstGate[4];
    for (int i = 0; i < 4; ++i) {
        firstGate[i] = 16;
        int orig = mapPod(i);
        int p0 = recs[tIdx].refState.pods[orig].passedCp;
        for (int k = tIdx + 1; k <= t15End; ++k) {
            if (recs[k].refState.pods[orig].passedCp > p0) {
                firstGate[i] = k - tIdx;
                break;
            }
        }
    }
    for (int i = 0; i < 4; ++i) {
        int orig = mapPod(i);
        const Pod &p = gCur.pods[i];
        Vec2 fwd = p.angleDeg < -0.5 ? normalize(tr.cp[p.nextCp] - podPos(p))
                                     : Vec2{fastCos(p.angleRad), fastSin(p.angleRad)};
        Vec2 lat = {-fwd.y, fwd.x};
        const Pod &f4 = recs[t4].refState.pods[orig];
        Vec2 dp = {f4.x - p.x, f4.y - p.y};
        Vec2 v4 = {f4.vx, f4.vy};
        planGt[i][4] = static_cast<float>(clampD(dot(dp, fwd) / 6000.0, -2.0, 2.0));
        planGt[i][5] = static_cast<float>(clampD(dot(dp, lat) / 6000.0, -2.0, 2.0));
        planGt[i][6] = static_cast<float>(clampD(dot(v4, fwd) / 1200.0, -2.0, 2.0));
        planGt[i][7] = static_cast<float>(clampD(dot(v4, lat) / 1200.0, -2.0, 2.0));
        planGt[i][8] = static_cast<float>(std::min(15, firstGate[i]) / 15.0);

        int oppBase = (i < 2) ? 2 : 0;
        int o0 = mapPod(oppBase), o1 = mapPod(oppBase + 1);
        int hitDt = 9, hitWhich = 0;
        float slowHit = 0.0f;
        for (int k = tIdx; k <= t8End; ++k) {
            uint16_t cm = recs[k].colMask;
            bool h0 = pairHitInMask(cm, orig, o0);
            bool h1 = pairHitInMask(cm, orig, o1);
            if (h0 || h1) {
                hitDt = (k - tIdx) + 1;
                hitWhich = h0 ? 1 : -1;
                int victim = h0 ? o0 : o1;
                if ((recs[k].slowMask >> victim) & 1u) slowHit = 1.0f;
                break;
            }
        }
        planGt[i][9] = static_cast<float>(std::min(8, hitDt) / 8.0);
        planGt[i][10] = static_cast<float>(hitWhich);
        planGt[i][11] = slowHit;
        int mate = i ^ 1;
        if (hitWhich == 1 && hitDt <= 6) planGt[i][2] = 1.0f;
        else if (hitWhich == -1 && hitDt <= 6) planGt[i][3] = 1.0f;
        else if (firstGate[i] <= firstGate[mate]) planGt[i][0] = 1.0f;
        else planGt[i][1] = 1.0f;
    }
}

struct SafeChunkWriter {
    std::mutex mtx;
    std::string prefix;
    uint64_t maxPerChunk = 750000;
    int chunkIdx = 0;
    uint64_t curCount = 0;
    uint64_t totalCount = 0;
    uint64_t piValidCount = 0;
    std::ofstream ofs;

    SafeChunkWriter(std::string p, uint64_t m) : prefix(std::move(p)), maxPerChunk(m) {}

    void openNextLocked() {
        closeCurLocked();
        char name[512];
        std::snprintf(name, sizeof(name), "%s_%02d.prepv2h", prefix.c_str(), chunkIdx++);
        ofs.open(name, std::ios::binary);
        const char magic[4] = {'P', 'V', '2', 'H'};
        uint32_t ver = 2, recSize = static_cast<uint32_t>(sizeof(SampleV2H));
        uint64_t zero = 0;
        ofs.write(magic, 4);
        ofs.write(reinterpret_cast<const char *>(&ver), 4);
        ofs.write(reinterpret_cast<const char *>(&recSize), 4);
        ofs.write(reinterpret_cast<const char *>(&zero), 8);
        curCount = 0;
    }

    void writeBatch(const std::vector<SampleV2H> &batch, uint64_t nPiValid) {
        std::lock_guard<std::mutex> lk(mtx);
        for (const auto &rec : batch) {
            if (!ofs.is_open() || curCount >= maxPerChunk) openNextLocked();
            ofs.write(reinterpret_cast<const char *>(&rec), sizeof(SampleV2H));
            ++curCount;
            ++totalCount;
        }
        piValidCount += nPiValid;
    }

    void closeCurLocked() {
        if (ofs.is_open()) {
            ofs.seekp(12);
            ofs.write(reinterpret_cast<const char *>(&curCount), 8);
            ofs.close();
        }
    }
};

} // namespace

int main(int argc, char **argv) {
    std::string specA = "v118", specB = "v118", outPrefix;
    int numGames = 16;
    int fixedWork = 192;
    int numThreads = 4;
    uint64_t baseSeed = 20261225ULL;
    bool exploiterA = false, exploiterB = false;
    int recordSide = -1; // -1 = both sides (symmetric self-play), 0 = only side A, 1 = only side B

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--a" && i + 1 < argc) specA = argv[++i];
        else if (a == "--b" && i + 1 < argc) specB = argv[++i];
        else if (a == "--out-prefix" && i + 1 < argc) outPrefix = argv[++i];
        else if (a == "--games" && i + 1 < argc) numGames = std::atoi(argv[++i]);
        else if (a == "--fixed" && i + 1 < argc) fixedWork = std::atoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) numThreads = std::max(1, std::atoi(argv[++i]));
        else if (a == "--seed" && i + 1 < argc) baseSeed = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--exploiter-a") exploiterA = true;
        else if (a == "--exploiter-b") exploiterB = true;
        else if (a == "--record-side" && i + 1 < argc) recordSide = std::atoi(argv[++i]);
    }
    if (outPrefix.empty()) {
        std::fprintf(stderr,
                     "Usage: league_selfplay --a <spec> --b <spec> --out-prefix <dir/prefix> "
                     "[--games N] [--fixed K] [--threads T] [--exploiter-a|--exploiter-b] [--record-side -1|0|1]\n");
        return 1;
    }

    auto modelA = loadModelSpec(specA);
    auto modelB = (specB == specA) ? nullptr : loadModelSpec(specB);
    const IModel *mPtr[2] = {modelA.get(), modelB ? modelB.get() : modelA.get()};

    SolverConfig baseCfg[2];
    for (int s = 0; s < 2; ++s) {
        baseCfg[s].fixedWork = fixedWork;
        baseCfg[s].useScout = true;
        baseCfg[s].adaptiveBudget = false;
        baseCfg[s].growMaxDepth = 10;
        baseCfg[s].cfrRounds = 256;
    }
    // Exploiter mode aggressively lowers interception delay threshold to mine blocking/stall exploits!
    if (exploiterA) baseCfg[0].proposer.minGuaranteedDelay = 1.2;
    if (exploiterB) baseCfg[1].proposer.minGuaranteedDelay = 1.2;

    const bool writeSamples = (outPrefix != "none");
    SafeChunkWriter writer(outPrefix, 750000);
    std::atomic<int> nextGame{0}, winsA{0}, draws{0}, winsB{0}, doneGames{0};
    auto t0 = nowNs();

    auto worker = [&](int tid) {
        SoloReach solo;
        SolverEngine engines[2];
        while (true) {
            int gIdx = nextGame.fetch_add(1);
            if (gIdx >= numGames) break;
            // Alternate seats across game pairs for strict color fairness
            bool flipSeats = (gIdx & 1) != 0;
            std::mt19937_64 rng(baseSeed + static_cast<uint64_t>(gIdx / 2) * 1315423911ULL + 7ULL);
            int laps = 3, numCp = 4, coords[MAX_CHECKPOINTS * 2] = {};
            GameState refG{};
            generateRandomMap(rng, laps, numCp, coords, refG);
            Track tr;
            tr.init(laps, numCp, coords);

            Context ctx[2];
            ctx[0].initMatch(laps, numCp, coords);
            ctx[1].initMatch(laps, numCp, coords);
            engines[0].rngState = static_cast<uint32_t>((baseSeed ^ (gIdx * 2654435761u) ^ (tid + 1)) | 1u);
            engines[1].rngState = static_cast<uint32_t>((baseSeed ^ (gIdx * 2246822519u) ^ (tid + 99)) | 1u);

            std::vector<TurnRecord> recs;
            recs.reserve(300);

            for (int turn = 1; turn <= MAX_TURNS && !refG.terminal; ++turn) {
                TurnRecord trRec{};
                trRec.refState = refG;
                Move allMv[4];
                for (int seat = 0; seat < 2; ++seat) {
                    int engIdx = flipSeats ? (1 - seat) : seat;
                    GameState viewG = (seat == 0) ? refG : swapPerspective(refG);
                    int raw[4][6];
                    stateToRawInput(viewG, raw);
                    ctx[seat].setTurnInput(turn, raw, nowNs());
                    ctx[seat].reconcileTurn(turn);
                    trRec.viewState[seat] = ctx[seat].state;
                    trRec.commit[seat] = ctx[seat].commitment;

                    Forecast fc{};
                    JointMove jm = engines[seat].decide(ctx[seat], solo, *mPtr[engIdx], baseCfg[engIdx], fc);
                    ctx[seat].lastOwnMoves[0] = jm.move[0];
                    ctx[seat].lastOwnMoves[1] = jm.move[1];
                    trRec.fc[seat] = fc;
                    allMv[2 * seat] = jm.move[0];
                    allMv[2 * seat + 1] = jm.move[1];
                }
                // Detect collisions & speed drop for Plan_GT
                double preSpd[4];
                for (int k = 0; k < 4; ++k) preSpd[k] = norm(podVel(refG.pods[k]));
                uint16_t cm = 0;
                for (int i = 0; i < 4; ++i) {
                    for (int j = i + 1; j < 4; ++j) {
                        Pod pa = refG.pods[i], pb = refG.pods[j];
                        GameState::accelerate(pa, allMv[i]);
                        GameState::accelerate(pb, allMv[j]);
                        if (freeFlightContactTime(pa, pb, 1.0) >= 0.0) {
                            int bit = (i == 0) ? (j - 1) : ((i == 1) ? (j + 1) : 5);
                            cm |= static_cast<uint16_t>(1u << bit);
                        }
                    }
                }
                refG.applyMoves(tr, allMv, 0);
                uint8_t sm = 0;
                if (cm) {
                    for (int k = 0; k < 4; ++k) {
                        if (preSpd[k] - norm(podVel(refG.pods[k])) >= 150.0) sm |= static_cast<uint8_t>(1u << k);
                    }
                }
                trRec.colMask = cm;
                trRec.slowMask = sm;
                recs.push_back(trRec);
            }

            int winnerSeat = refG.terminal ? refG.winner : RESULT_DRAW; // 0=seat0, 1=seat1, 2=draw
            int winnerEng = (winnerSeat == RESULT_DRAW) ? RESULT_DRAW : (flipSeats ? (1 - winnerSeat) : winnerSeat);
            if (winnerEng == 0) ++winsA;
            else if (winnerEng == 1) ++winsB;
            else ++draws;

            // Convert trajectory into compact PV2H samples
            if (writeSamples) {
            std::vector<SampleV2H> batch;
            batch.reserve(recs.size() * 2);
            uint64_t localPiValid = 0;
            const int nT = static_cast<int>(recs.size());

            for (int ti = 0; ti < nT; ++ti) {
                for (int seat = 0; seat < 2; ++seat) {
                    int engIdx = flipSeats ? (1 - seat) : seat;
                    if (recordSide >= 0 && engIdx != recordSide) continue;
                    const GameState &g = recs[ti].viewState[seat];
                    const Forecast &fc = recs[ti].fc[seat];

                    SampleV2H rec{};
                    rec.gameId = static_cast<uint32_t>(gIdx);
                    rec.turn = static_cast<uint16_t>(ti);
                    rec.split = 0;
                    rec.side = static_cast<uint8_t>(seat);
                    rec.isFull = 1;
                    int signedW = (winnerSeat == RESULT_DRAW) ? 0 : (winnerSeat == seat ? 1 : -1);
                    rec.wdlClass = signedW > 0 ? 0 : (signedW == 0 ? 1 : 2);
                    rec.qRoot = static_cast<float>(clampD(fc.r.value, -1.0, 1.0));

                    float xPodF[4][V2_POD_DIM], xPairF[V2_NUM_PAIRS][V2_PAIR_DIM];
                    extractFeaturesV2(tr, g, recs[ti].commit[seat], solo, xPodF, xPairF);
                    for (int i = 0; i < 4; ++i)
                        for (int k = 0; k < V2_POD_DIM; ++k) rec.xPod[i][k] = f32ToF16(xPodF[i][k]);
                    for (int e = 0; e < V2_NUM_PAIRS; ++e)
                        for (int k = 0; k < V2_PAIR_DIM; ++k) rec.xPair[e][k] = f32ToF16(xPairF[e][k]);

                    float planF[4][12];
                    computePlanGtFromRecords(tr, recs, ti, seat, g, planF);
                    rec.hasPlanGt = (ti + 4 < nT) ? 1 : 0;
                    for (int i = 0; i < 4; ++i)
                        for (int k = 0; k < 12; ++k) rec.planGt[i][k] = f32ToF16(planF[i][k]);

                    // Project equilibrium root policy fc.row/fc.p into canonical 98-slot physical groups
                    std::memset(rec.slotGroup, -1, sizeof(rec.slotGroup));
                    int ord[4];
                    assignRoles(tr, g, 0, ord);
                    bool danger[4];
                    computeShieldDanger(g, danger);
                    uint8_t mask0[7], mask1[7];
                    legalMask7(g.pods[0], danger[0], mask0);
                    legalMask7(g.pods[1], danger[1], mask1);
                    std::map<CmdKey, int> key2grp;
                    int nGrp = 0;
                    for (int slot = 0; slot < 98; ++slot) {
                        int br = slot / 49, code = slot % 49, rIdx = code / 7, sIdx = code % 7;
                        bool leg = (br == 0) ? (mask0[rIdx] && mask1[sIdx]) : (mask1[rIdx] && mask0[sIdx]);
                        if (!leg) continue;
                        CmdKey k = decodeEntityKey(tr, g, br == 0 ? 0 : 1, br == 0 ? 1 : 0, ord[2], rIdx, sIdx);
                        auto it = key2grp.find(k);
                        if (it == key2grp.end()) {
                            key2grp[k] = nGrp;
                            rec.slotGroup[slot] = static_cast<int8_t>(nGrp);
                            ++nGrp;
                        } else {
                            rec.slotGroup[slot] = static_cast<int8_t>(it->second);
                        }
                    }
                    double sumP = 0.0, gP[98] = {};
                    for (int i = 0; i < fc.n; ++i) {
                        if (fc.p[i] <= 1e-6) continue;
                        auto it = key2grp.find(toCmdKey(fc.row[i]));
                        if (it != key2grp.end()) {
                            gP[it->second] += fc.p[i];
                            sumP += fc.p[i];
                        }
                    }
                    if (sumP > 0.05) {
                        rec.piValid = 1;
                        ++localPiValid;
                        int np = 0;
                        for (int gr = 0; gr < nGrp && np < kMaxSparsePi; ++gr) {
                            if (gP[gr] > 1e-6) {
                                rec.piIdx[np] = static_cast<uint8_t>(gr);
                                rec.piVal[np] = static_cast<uint16_t>(
                                    std::clamp(std::llround((gP[gr] / sumP) * 65535.0), 1LL, 65535LL));
                                ++np;
                            }
                        }
                        rec.nPi = static_cast<uint8_t>(np);
                    }
                    batch.push_back(rec);
                }
            }
            writer.writeBatch(batch, localPiValid);
            }
            int d = ++doneGames;
            if (d % 8 == 0 || d == numGames) {
                std::printf("  games %d/%d (%.1fs) | WDL_A=%d-%d-%d | samples=%llu piValid=%llu\n",
                            d, numGames, elapsedMs(t0) * 1e-3, winsA.load(), draws.load(), winsB.load(),
                            static_cast<unsigned long long>(writer.totalCount),
                            static_cast<unsigned long long>(writer.piValidCount));
                std::fflush(stdout);
            }
        }
    };

    std::vector<std::thread> pool;
    for (int t = 0; t < numThreads; ++t) pool.emplace_back(worker, t);
    for (auto &th : pool) th.join();
    writer.closeCurLocked();
    std::printf("LEAGUE SELFPLAY DONE: %d games in %.1fs | WDL_A=%d-%d-%d | samples=%llu piValid=%llu (%d chunks)\n",
                numGames, elapsedMs(t0) * 1e-3, winsA.load(), draws.load(), winsB.load(),
                static_cast<unsigned long long>(writer.totalCount),
                static_cast<unsigned long long>(writer.piValidCount), writer.chunkIdx);
    return 0;
}
