// Compact FP16 + Sparse-Policy C++17 Preprocessor: 319 .sp122 shards -> chunked .prepv2h files.
// 1,592 bytes/sample (2.1x smaller than FP32) -> fits ~900k samples per ~1.4 GB chunk in RAM cleanly!
// Zero feature drift: calls F:/MPR/src/geometry/features_v2.hpp directly.
#include "../geometry/features_v2.hpp"
#include "../proposer/menu.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <tuple>
#include <vector>

using namespace mpr;

namespace {

static uint32_t crc32Bytes(const uint8_t *data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= data[i];
        for (int b = 0; b < 8; ++b)
            crc = (crc >> 1) ^ (0xEDB88320u & (-(static_cast<int32_t>(crc & 1u))));
    }
    return ~crc;
}

// IEEE-754 float32 -> float16 (round-to-nearest-even)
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

template <typename T> static T rd(const uint8_t *buf, size_t &p) {
    T val;
    std::memcpy(&val, buf + p, sizeof(T));
    p += sizeof(T);
    return val;
}

struct CmdKey {
    int32_t tx0, ty0, th0, tx1, ty1, th1;
    bool operator<(const CmdKey &o) const {
        return std::tie(tx0, ty0, th0, tx1, ty1, th1) <
               std::tie(o.tx0, o.ty0, o.th0, o.tx1, o.ty1, o.th1);
    }
};

struct RawArm {
    CmdKey key;
    uint16_t n, c;
};

struct RawSide {
    double bPods[4][11];
    int32_t bTo[2], bTp[2];
    uint32_t bTurn;
    uint8_t isFull;
    float qRoot;
    float auxLabels[12];
    uint16_t auxValid;
    std::vector<RawArm> arms;
};

struct RawTurn {
    uint16_t colMask;
    uint8_t slowMask;
    double refPods[4][11];
    RawSide sides[2];
};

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
    uint16_t xPod[4][V2_POD_DIM];            // 512 B (FP16)
    uint16_t xPair[V2_NUM_PAIRS][V2_PAIR_DIM]; // 768 B (FP16)
    int8_t slotGroup[98];                    // 98 B
    uint8_t nPi;                             // 1 B
    uint8_t piIdx[kMaxSparsePi];             // 24 B
    uint16_t piVal[kMaxSparsePi];            // 48 B (u16 fixed-point / 65535)
    uint16_t planGt[4][12];                  // 96 B (FP16)
    uint16_t auxGt[12];                      // 24 B (FP16)
    uint16_t auxValid;                       // 2 B
    uint8_t pad[3];                          // 3 B -> total 1592 B (8-byte aligned)
};
#pragma pack(pop)
static_assert(sizeof(SampleV2H) == 1592, "Expected 1592 bytes");

static GameState podsToGameState(const double arr[4][11], const int32_t to[2], const int32_t tp[2],
                                 int turn) {
    GameState g{};
    g.turn = turn;
    g.timeout[0] = to[0]; g.timeout[1] = to[1];
    g.teamPassed[0] = tp[0]; g.teamPassed[1] = tp[1];
    for (int i = 0; i < 4; ++i) {
        Pod &p = g.pods[i];
        p.x = arr[i][0]; p.y = arr[i][1]; p.vx = arr[i][2]; p.vy = arr[i][3];
        p.angleDeg = arr[i][4]; p.angleRad = arr[i][5];
        p.nextCp = static_cast<int>(std::llround(arr[i][6]));
        p.passedCp = static_cast<int>(std::llround(arr[i][7]));
        p.shieldCd = static_cast<int>(std::llround(arr[i][8]));
        p.shielded = arr[i][9] > 0.5;
        p.boostAvail = arr[i][10] > 0.5;
    }
    return g;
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

static bool pairHitInMask(uint16_t mask, int a, int b) {
    if (a > b) std::swap(a, b);
    int bit = (a == 0) ? (b - 1) : ((a == 1) ? (b + 1) : 5);
    return ((mask >> bit) & 1u) != 0;
}

static void computePlanGt(const Track &tr, const std::vector<RawTurn> &turns, int tIdx, int side,
                          const GameState &gCur, float planGt[4][12]) {
    std::memset(planGt, 0, sizeof(float) * 48);
    const int nT = static_cast<int>(turns.size());
    const int t4 = std::min(nT - 1, tIdx + 4);
    const int t8End = std::min(nT - 1, tIdx + 8);
    const int t15End = std::min(nT - 1, tIdx + 15);
    auto mapPod = [side](int localIdx) { return side == 0 ? localIdx : (localIdx ^ 2); };

    int firstGate[4];
    for (int i = 0; i < 4; ++i) {
        firstGate[i] = 16;
        int orig = mapPod(i);
        int p0 = static_cast<int>(std::llround(turns[tIdx].refPods[orig][7]));
        for (int k = tIdx + 1; k <= t15End; ++k) {
            if (static_cast<int>(std::llround(turns[k].refPods[orig][7])) > p0) {
                firstGate[i] = k - tIdx;
                break;
            }
        }
    }
    for (int i = 0; i < 4; ++i) {
        int orig = mapPod(i);
        const Pod &p = gCur.pods[i];
        Vec2 fwd = p.angleDeg < -0.5 ? normalize(tr.cp[p.nextCp] - podPos(p))
                                     : Vec2{std::cos(p.angleRad), std::sin(p.angleRad)};
        Vec2 lat = {-fwd.y, fwd.x};
        const double *fut4 = turns[t4].refPods[orig];
        Vec2 dp = {fut4[0] - p.x, fut4[1] - p.y};
        Vec2 v4 = {fut4[2], fut4[3]};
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
            uint16_t cm = turns[k].colMask;
            bool h0 = pairHitInMask(cm, orig, o0);
            bool h1 = pairHitInMask(cm, orig, o1);
            if (h0 || h1) {
                hitDt = (k - tIdx) + 1;
                hitWhich = h0 ? 1 : -1;
                int victim = h0 ? o0 : o1;
                if ((turns[k].slowMask >> victim) & 1u) slowHit = 1.0f;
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

struct ChunkWriter {
    std::string prefix;
    uint64_t maxPerChunk = 800000;
    int chunkIdx = 0;
    uint64_t curCount = 0;
    uint64_t totalCount = 0;
    std::ofstream ofs;

    ChunkWriter(std::string p, uint64_t m) : prefix(std::move(p)), maxPerChunk(m) {}

    void openNext() {
        closeCur();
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

    void write(const SampleV2H &rec) {
        if (!ofs.is_open() || curCount >= maxPerChunk) openNext();
        ofs.write(reinterpret_cast<const char *>(&rec), sizeof(SampleV2H));
        ++curCount;
        ++totalCount;
    }

    void closeCur() {
        if (ofs.is_open()) {
            ofs.seekp(12);
            ofs.write(reinterpret_cast<const char *>(&curCount), 8);
            ofs.close();
        }
    }
};

} // namespace

int main(int argc, char **argv) {
    std::string outDir;
    std::string shardListFile;
    int stride = 1; // optional turn subsampling if desired (default 1 = keep every turn)
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--out-dir" && i + 1 < argc) outDir = argv[++i];
        else if (a == "--shards-file" && i + 1 < argc) shardListFile = argv[++i];
        else if (a == "--stride" && i + 1 < argc) stride = std::max(1, std::atoi(argv[++i]));
    }
    if (outDir.empty() || shardListFile.empty()) {
        std::fprintf(stderr, "Usage: prep_v2_compact --out-dir <dir> --shards-file <list.txt> [--stride K]\n");
        return 1;
    }

    std::vector<std::string> inputs;
    {
        std::ifstream lf(shardListFile);
        std::string line;
        while (std::getline(lf, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
            if (!line.empty()) inputs.push_back(line);
        }
    }

    ChunkWriter trainW{outDir + "/train", 750000};
    ChunkWriter devW{outDir + "/dev", 750000};
    SoloReach solo;

    int gamesRead = 0, gamesKept = 0, gamesSkipped = 0;
    uint64_t piValidCount = 0;

    for (size_t si = 0; si < inputs.size(); ++si) {
        std::ifstream ifs(inputs[si], std::ios::binary);
        if (!ifs) continue;
        char head[12];
        if (!ifs.read(head, 12) || std::memcmp(head, "SP122V01", 8) != 0) continue;
        uint32_t spVer = 0;
        std::memcpy(&spVer, head + 8, 4);

        while (true) {
            uint32_t chunkLen = 0, expectCrc = 0;
            if (!ifs.read(reinterpret_cast<char *>(&chunkLen), 4)) break;
            if (!ifs.read(reinterpret_cast<char *>(&expectCrc), 4)) break;
            if (chunkLen < 61 || chunkLen > 32 * 1024 * 1024) break;
            std::vector<uint8_t> buf(chunkLen);
            if (!ifs.read(reinterpret_cast<char *>(buf.data()), chunkLen)) break;
            if (crc32Bytes(buf.data(), chunkLen) != expectCrc) continue;

            ++gamesRead;
            size_t p = 0;
            uint32_t gameId = rd<uint32_t>(buf.data(), p);
            (void)rd<uint32_t>(buf.data(), p);
            uint8_t split = rd<uint8_t>(buf.data(), p);
            (void)rd<uint64_t>(buf.data(), p);
            (void)rd<uint8_t>(buf.data(), p);
            uint8_t laps = rd<uint8_t>(buf.data(), p);
            uint8_t numCp = rd<uint8_t>(buf.data(), p);
            int coords[MAX_CHECKPOINTS * 2] = {};
            for (int c = 0; c < numCp * 2; ++c) coords[c] = rd<int32_t>(buf.data(), p);

            char eng0[17] = {}, eng1[17] = {};
            std::memcpy(eng0, buf.data() + p, 16); p += 16;
            std::memcpy(eng1, buf.data() + p, 16); p += 16;
            int8_t winner = rd<int8_t>(buf.data(), p);
            p += 3; // endReason, rem0, rem1
            uint8_t fault = rd<uint8_t>(buf.data(), p);
            uint32_t nTurns = rd<uint32_t>(buf.data(), p);

            if (fault != 0 || std::strcmp(eng0, eng1) != 0 || split > 1) {
                ++gamesSkipped;
                continue;
            }

            Track tr;
            tr.init(laps, numCp, coords);
            std::vector<RawTurn> turns(nTurns);
            for (uint32_t ti = 0; ti < nTurns; ++ti) {
                auto &rt = turns[ti];
                p += 28; // turn, refTo[2], refTp[2], refHash
                rt.colMask = rd<uint16_t>(buf.data(), p);
                rt.slowMask = rd<uint8_t>(buf.data(), p);
                std::memcpy(rt.refPods, buf.data() + p, sizeof(rt.refPods)); p += sizeof(rt.refPods);
                p += 12 * 4; // cmdAll
                for (int s = 0; s < 2; ++s) {
                    auto &rs = rt.sides[s];
                    p += 1; // bSide
                    rs.bTurn = rd<uint32_t>(buf.data(), p);
                    rs.bTo[0] = rd<int32_t>(buf.data(), p);
                    rs.bTo[1] = rd<int32_t>(buf.data(), p);
                    rs.bTp[0] = rd<int32_t>(buf.data(), p);
                    rs.bTp[1] = rd<int32_t>(buf.data(), p);
                    p += 8; // bHash
                    std::memcpy(rs.bPods, buf.data() + p, sizeof(rs.bPods)); p += sizeof(rs.bPods);
                    p += 24 * 4 + 6 * 4 + 4; // obs_int, lastCmd, budget, completed
                    rs.isFull = rd<uint8_t>(buf.data(), p);
                    rs.qRoot = rd<float>(buf.data(), p);
                    p += 4 + 6 * 4; // chosenAct, finalCmd
                    std::memcpy(rs.auxLabels, buf.data() + p, sizeof(rs.auxLabels)); p += sizeof(rs.auxLabels);
                    rs.auxValid = rd<uint16_t>(buf.data(), p);
                    uint16_t nArms = rd<uint16_t>(buf.data(), p);
                    rs.arms.resize(nArms);
                    for (uint16_t a = 0; a < nArms; ++a) {
                        p += 4; // action
                        auto &ar = rs.arms[a];
                        ar.key.tx0 = rd<int32_t>(buf.data(), p);
                        ar.key.ty0 = rd<int32_t>(buf.data(), p);
                        ar.key.th0 = rd<int32_t>(buf.data(), p);
                        ar.key.tx1 = rd<int32_t>(buf.data(), p);
                        ar.key.ty1 = rd<int32_t>(buf.data(), p);
                        ar.key.th1 = rd<int32_t>(buf.data(), p);
                        p += 1; // source
                        ar.n = rd<uint16_t>(buf.data(), p);
                        ar.c = rd<uint16_t>(buf.data(), p);
                        p += 4; // valSum
                    }
                    if (spVer >= 2) {
                        p += 4;
                        uint8_t no = rd<uint8_t>(buf.data(), p);
                        uint8_t ne = rd<uint8_t>(buf.data(), p);
                        uint8_t n0 = rd<uint8_t>(buf.data(), p);
                        p += 4u * no + 4u * ne + 12u * n0;
                    }
                }
            }

            ++gamesKept;
            TeamCommitment rollCommit[2];
            for (uint32_t ti = 0; ti < nTurns; ++ti) {
                for (int s = 0; s < 2; ++s) {
                    const auto &rs = turns[ti].sides[s];
                    GameState g = podsToGameState(rs.bPods, rs.bTo, rs.bTp, static_cast<int>(rs.bTurn));
                    int ord[4];
                    assignRoles(tr, g, 0, ord);
                    int rivalLead = ord[2];

                    // Always keep full-search policy turns; apply optional stride only to shallow turns
                    bool keepTurn = rs.isFull || ((ti % static_cast<uint32_t>(stride)) == 0);
                    if (keepTurn) {
                        SampleV2H rec{};
                        rec.gameId = gameId;
                        rec.turn = static_cast<uint16_t>(ti);
                        rec.split = split;
                        rec.side = static_cast<uint8_t>(s);
                        rec.isFull = rs.isFull;
                        int signedW = (s == 0) ? static_cast<int>(winner) : -static_cast<int>(winner);
                        rec.wdlClass = signedW > 0 ? 0 : (signedW == 0 ? 1 : 2);
                        rec.qRoot = rs.qRoot;
                        rec.auxValid = rs.auxValid;
                        for (int k = 0; k < 12; ++k) rec.auxGt[k] = f32ToF16(rs.auxLabels[k]);

                        float xPodF[4][V2_POD_DIM], xPairF[V2_NUM_PAIRS][V2_PAIR_DIM];
                        extractFeaturesV2(tr, g, rollCommit[s], solo, xPodF, xPairF);
                        for (int i = 0; i < 4; ++i)
                            for (int k = 0; k < V2_POD_DIM; ++k) rec.xPod[i][k] = f32ToF16(xPodF[i][k]);
                        for (int e = 0; e < V2_NUM_PAIRS; ++e)
                            for (int k = 0; k < V2_PAIR_DIM; ++k) rec.xPair[e][k] = f32ToF16(xPairF[e][k]);

                        float planF[4][12];
                        computePlanGt(tr, turns, static_cast<int>(ti), s, g, planF);
                        rec.hasPlanGt = (ti + 4 < nTurns) ? 1 : 0;
                        for (int i = 0; i < 4; ++i)
                            for (int k = 0; k < 12; ++k) rec.planGt[i][k] = f32ToF16(planF[i][k]);

                        std::memset(rec.slotGroup, -1, sizeof(rec.slotGroup));
                        if (rs.isFull && !rs.arms.empty()) {
                            bool danger[4];
                            computeShieldDanger(g, danger);
                            uint8_t mask0[7], mask1[7];
                            legalMask7(g.pods[0], danger[0], mask0);
                            legalMask7(g.pods[1], danger[1], mask1);
                            std::map<CmdKey, int> key2grp;
                            int nGrp = 0;
                            for (int slot = 0; slot < 98; ++slot) {
                                int br = slot / 49, code = slot % 49, rIdx = code / 7, sIdx = code % 7;
                                bool leg = (br == 0) ? (mask0[rIdx] && mask1[sIdx])
                                                     : (mask1[rIdx] && mask0[sIdx]);
                                if (!leg) continue;
                                CmdKey k = decodeEntityKey(tr, g, br == 0 ? 0 : 1, br == 0 ? 1 : 0,
                                                           rivalLead, rIdx, sIdx);
                                auto it = key2grp.find(k);
                                if (it == key2grp.end()) {
                                    key2grp[k] = nGrp;
                                    rec.slotGroup[slot] = static_cast<int8_t>(nGrp);
                                    ++nGrp;
                                } else {
                                    rec.slotGroup[slot] = static_cast<int8_t>(it->second);
                                }
                            }
                            double sumU = 0.0, gU[98] = {};
                            for (const auto &ar : rs.arms) {
                                double u = static_cast<double>(ar.n > ar.c ? (ar.n - ar.c) : 0);
                                auto it = key2grp.find(ar.key);
                                if (it != key2grp.end() && u > 0.0) {
                                    gU[it->second] += u;
                                    sumU += u;
                                }
                            }
                            if (sumU > 0.0) {
                                rec.piValid = 1;
                                ++piValidCount;
                                int np = 0;
                                for (int gr = 0; gr < nGrp && np < kMaxSparsePi; ++gr) {
                                    if (gU[gr] > 0.0) {
                                        rec.piIdx[np] = static_cast<uint8_t>(gr);
                                        rec.piVal[np] = static_cast<uint16_t>(
                                            std::clamp(std::llround((gU[gr] / sumU) * 65535.0), 1LL, 65535LL));
                                        ++np;
                                    }
                                }
                                rec.nPi = static_cast<uint8_t>(np);
                            }
                        }
                        if (split == 0) trainW.write(rec);
                        else devW.write(rec);
                    }

                    for (int k = 0; k < 2; ++k) {
                        auto &cm = rollCommit[s].pod[k];
                        bool isRun = (k == ord[0]);
                        bool same = cm.valid && ((isRun && cm.roleRun > 0.5f) ||
                                                 (!isRun && cm.roleIntercept > 0.5f));
                        cm.roleRun = isRun ? 1.0f : 0.0f;
                        cm.roleIntercept = isRun ? 0.0f : 1.0f;
                        cm.commitAge = same ? std::min(30, cm.commitAge + 1) : 1;
                        cm.goalWorld = isRun ? tr.cp[g.pods[k].nextCp] : tr.cp[g.pods[rivalLead].nextCp];
                        cm.valid = true;
                    }
                }
            }
        }
        if ((si + 1) % 32 == 0 || si + 1 == inputs.size()) {
            std::printf("  shard %zu/%zu: keptSym=%d train=%llu dev=%llu piValid=%llu\n",
                        si + 1, inputs.size(), gamesKept,
                        static_cast<unsigned long long>(trainW.totalCount),
                        static_cast<unsigned long long>(devW.totalCount),
                        static_cast<unsigned long long>(piValidCount));
            std::fflush(stdout);
        }
    }
    trainW.closeCur();
    devW.closeCur();
    std::printf("DONE: read=%d keptSym=%d skipped=%d train=%llu (%d chunks) dev=%llu (%d chunks) piValid=%llu\n",
                gamesRead, gamesKept, gamesSkipped,
                static_cast<unsigned long long>(trainW.totalCount), trainW.chunkIdx,
                static_cast<unsigned long long>(devW.totalCount), devW.chunkIdx,
                static_cast<unsigned long long>(piValidCount));
    return 0;
}
