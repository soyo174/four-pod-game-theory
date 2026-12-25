#pragma once
// L4 Unified Two-Stage Solver Engine:
//   Stage 1: Deep Information-Set Scout (up to depth 64, indexed by legal private/public records)
//   Stage 2: Public-History Refinement Compiler (V124 Growing + sequence-form CFR+ duality bounds)
//   Fallback: V123 1-ply exact minimax Duel matrix (< 1 ms) + cleanFinish hard certificate.
// Zero global state, zero #ifdef spaghetti — all options controlled via SolverConfig.
#include "../core/belief.hpp"
#include "../geometry/certificates.hpp"
#include "../proposer/tactics.hpp"
#include "duel.hpp"
#include "sequence.hpp"

namespace mpr {

struct SolverConfig {
    double ordinaryMs = 45.0;
    double openingMs = 600.0;
    int fixedWork = 0;           // > 0: deterministic iteration cap (ignores wall clock)
    bool useScout = true;        // deep information-set exploration before Growing
    double scoutFraction = 0.85; // default fraction of turn budget spent on Scout
    bool adaptiveBudget = false; // opt-in experimental adaptive handoff (off by default; fixed 0.85 tested stronger)
    int growMaxDepth = 12;       // max refinement depth for Growing (matches bold_dev depth 8-12)
    int growWaves = 28;
    int growBranch = 2;
    int cfrRounds = 512;
    double trustWeight = 0.012;  // V124_TRUST prior regularization on unresolved leaves (0 disables)
    bool enableTune = true;      // mid-Scout unilateral fine-angle/thrust refinement (v124/tune.hpp)
    bool useCleanFinish = true;
    ProposerConfig proposer;
};

struct Forecast {
    JointMove row[kMenuCapacity];
    double p[kMenuCapacity] = {};
    seq::Result r;
    int depth = 0, n = 0, leaves = 0, terms = 0, scoutIters = 0, selected = 0;
    bool usedCleanFinish = false;
    bool usedDuelFallback = false;
};

struct InfoMemory {
    struct Record {
        int next = -1, type = 0;
        Readings obs;
        seq::Set h;
    };
    std::vector<int> head;
    std::vector<Record> record;
    std::vector<JointMove> action;
    std::vector<int> origin;
    std::vector<double> prior;
    std::vector<double> charge;
    int ties = 0;

    void reset() {
        head.assign(1, -1);
        record.clear();
        action.resize(1);
        origin.assign(1, 0);
        prior.assign(1, 1.0);
        charge.assign(1, 0.0);
        ties = 0;
    }

    template <typename MenuFn>
    seq::Set get(seq::Flow &flow, const Public &pub, const GameState &g, int side, int previous,
                 int type, int depth, int count, MenuFn &&makeMenu, bool scoutScale = true) {
        for (int i = head[previous]; i >= 0; i = record[i].next) {
            const auto &d = record[i];
            if (d.type == type && d.obs.equal(pub.obs)) {
                ++ties;
                return d.h;
            }
        }
        Menu list = makeMenu(pub, g, side, origin[previous], type, depth, count);
        seq::Set h = flow.add(previous, list.n, depth);
        record.push_back({head[previous], type, pub.obs, h});
        head[previous] = static_cast<int>(record.size()) - 1;
        double total = 0.0;
        for (int i = 0; i < list.n; ++i) total += std::exp(-list.fee[i]);
        double denom = scoutScale ? (1.0 + 3.0 * depth) : (1.0 + 0.45 * depth);
        for (int i = 0; i < list.n; ++i) {
            origin.push_back(list.origin[i]);
            action.push_back(list.item[i]);
            head.push_back(-1);
            prior.push_back(prior[previous] * std::exp(-list.fee[i]) / std::max(1e-12, total));
            charge.push_back(charge[previous] + list.fee[i] / denom);
        }
        return h;
    }
};

struct SolverEngine {
    struct Stats {
        int n = 0;
        double sum = 0.0;
        void see(double v) {
            ++n;
            sum += v;
        }
    };

    struct ScoutPath {
        GameState state;
        Public pub;
        seq::Set h[2];
        int link[kMenuCapacity * kMenuCapacity] = {};
        Stats score;
    };

    struct GrowPoint {
        GameState g;
        int x = 0, y = 0, next = -1, label = 0;
        double weight = 1.0, base = 0.0;
        bool split = false;
        int scoutPath = -1;
    };

    struct GrowBundle {
        Public pub;
        int depth = 0, first = -1, peer = -1, length = 0;
        double priority = 0.0;
    };

    // Scout buffers
    std::vector<ScoutPath> scoutTree;
    InfoMemory scoutBook[2];
    seq::Flow scoutIndex[2];
    std::vector<Stats> scoutInfo[2];
    int scoutRoot[2] = {-1, -1};
    int scoutReserve[2][2] = {};
    int scoutIterations = 0;

    // Growing / sequence-form buffers
    seq::Game game;
    InfoMemory mem[2];
    std::vector<GrowPoint> points;
    std::vector<GrowBundle> pool;
    std::vector<int> order;
    seq::Vec br[2];
    seq::Set firstSet;
    uint32_t rngState = 124u;

    double evalLeaf(const Context &ctx, const GameState &g, const SoloReach &solo,
                    const IModel &model) const {
        // Use empty commitment for leaf value evaluation so PodGraph-v2 remains strictly
        // team-swap anti-symmetric and free of stale root goalWorld coordinates at depth >= 1.
        static const TeamCommitment kNoCommit{};
        return static_cast<double>(model.evalValue(ctx.track, g, kNoCommit, solo));
    }

    int scoutNewPath(const Context &ctx, const GameState &g, const Public &pub,
                     const SoloReach &solo, const IModel &model) {
        int id = static_cast<int>(scoutTree.size());
        scoutTree.emplace_back();
        auto &p = scoutTree.back();
        p.state = g;
        p.pub = pub;
        p.score.see(evalLeaf(ctx, g, solo, model));
        return id;
    }

    int scoutChoose(int s, seq::Set h) const {
        const auto &v = scoutInfo[s];
        const auto &q = scoutBook[s].prior;
        int totalN = 0, bestIdx = h.first;
        double sum = 0.0, bestU = -1e20;
        for (int i = h.first; i < h.first + h.count; ++i) {
            totalN += v[i].n;
            sum += v[i].sum;
        }
        double mean = totalN ? sum / totalN : 0.0;
        double scale = 1.0 - 0.70 * mean * mean;
        double c = (h.depth ? 0.65 : 1.12) * scale * std::sqrt(1.0 + totalN) /
                   std::max(1e-9, q[h.parent]);
        for (int i = h.first; i < h.first + h.count; ++i) {
            double u = v[i].n ? v[i].sum / v[i].n : mean - 0.3 * scale;
            u += c * q[i] / (1.0 + v[i].n);
            if (u > bestU) {
                bestIdx = i;
                bestU = u;
            }
            if (h.depth && !v[i].n) break;
        }
        return bestIdx;
    }

    double scoutVisit(const Context &ctx, const SoloReach &solo, const IModel &model,
                      const SolverConfig &cfg, int id, int x, int y, int w, int d) {
        if (scoutTree[id].state.terminal || d >= 64) {
            return scoutTree[id].score.sum / std::max(1, scoutTree[id].score.n);
        }
        if (!scoutTree[id].h[0].count) {
            // Only run expensive interception/survival checks at root (d == 0) to maximize Scout throughput!
            ProposerConfig nodeCfg = cfg.proposer;
            if (d > 0) {
                nodeCfg.enableIntercept = false;
                nodeCfg.enableSurvival = false;
                nodeCfg.contNet = nullptr;
                nodeCfg.contV3Net = nullptr;
            }
            auto makeBase = [&](const Public &pub, const GameState &gs, int s, int, int, int dep,
                                int count) {
                static const TeamCommitment kNoCommit{};
                const TeamCommitment &cm = (dep == 0 && s == 0) ? ctx.commitment : kNoCommit;
                return proposeMenu(ctx.track, pub.view(s, gs), s, count, solo, &model, cm, nodeCfg);
            };
            for (int s : {0, 1}) {
                int cnt = !d ? (cfg.enableTune ? kMenuCapacity : 12) : (d == 1 ? 8 : 6);
                scoutTree[id].h[s] =
                    scoutBook[s].get(scoutIndex[s], scoutTree[id].pub, scoutTree[id].state, s,
                                     s ? y : x, (s && !d) ? w : 0, d, cnt, makeBase);
                if (!d && cfg.enableTune) {
                    int &resN = scoutReserve[s][s ? w : 0];
                    if (!resN) {
                        resN = scoutTree[id].h[s].count;
                        scoutTree[id].h[s].count = std::min(resN, 9);
                    } else if (!s) {
                        scoutTree[id].h[s].count = scoutTree[scoutRoot[0]].h[0].count;
                    }
                }
                scoutInfo[s].resize(scoutIndex[s].n);
            }
        }
        int u = scoutChoose(0, scoutTree[id].h[0]);
        int v = scoutChoose(1, scoutTree[id].h[1]);
        int k = kMenuCapacity * (u - scoutTree[id].h[0].first) + (v - scoutTree[id].h[1].first);
        int j = scoutTree[id].link[k];
        double val = 0.0;
        if (!j) {
            GameState next = scoutTree[id].state;
            Move mv[4] = {scoutBook[0].action[u].move[0], scoutBook[0].action[u].move[1],
                          scoutBook[1].action[v].move[0], scoutBook[1].action[v].move[1]};
            next.applyMoves(ctx.track, mv, ctx.collisionOrderXor);
            Public seen;
            seen.advanceFrom(ctx.track, scoutTree[id].pub, next);
            j = scoutNewPath(ctx, next, seen, solo, model);
            scoutTree[id].link[k] = j;
            val = scoutTree[j].score.sum;
        } else {
            val = scoutVisit(ctx, solo, model, cfg, j, u, v, w, d + 1);
        }
        if (!scoutTree[j].state.terminal) val *= 0.995;
        scoutTree[id].score.see(val);
        scoutInfo[0][u].see(val);
        scoutInfo[1][v].see(-val);
        return val;
    }

    // Mid-Scout unilateral fine-angle & intermediate-thrust deviation search (from v124/tune.hpp).
    void runScoutTune(const Context &ctx, const SoloReach &solo, const IModel &model,
                      const SolverConfig &cfg, int s, int w, double alt, double stopMs) {
        auto &me = scoutBook[s];
        auto &cur = scoutTree[scoutRoot[w]];
        seq::Set &h = cur.h[s];
        int resN = scoutReserve[s][s ? w : 0];
        if (!h.count || h.count >= resN) return;
        int worlds = alt > 0.0 ? 2 : 1;
        auto leading = [&](int team, int t, int skip) {
            seq::Set a = scoutTree[scoutRoot[t]].h[team];
            int r = -1;
            for (int i = a.first; i < a.first + a.count; ++i) {
                if (i != skip && (r < 0 || scoutInfo[team][i].n > scoutInfo[team][r].n)) r = i;
            }
            return r;
        };
        int start = leading(s, w, -1), second = leading(s, w, start);
        if (start < 0 || second < 0) return;

        int vs[2][2];
        double part[2];
        for (int t = 0; t < worlds; ++t) {
            vs[t][0] = leading(1 - s, t, -1);
            vs[t][1] = leading(1 - s, t, vs[t][0]);
            if (vs[t][1] < 0) return;
            double a = scoutInfo[1 - s][vs[t][0]].n, b = scoutInfo[1 - s][vs[t][1]].n;
            part[t] = clampD(b / (1.0 + a + b), 0.10, 0.42);
        }

        struct Option {
            JointMove move;
            double quality;
        };
        Option arr[160];
        int n = 0;
        auto tryOne = [&](const JointMove &m) {
            if (n >= 160 || (!cfg.fixedWork && ctx.elapsed() >= stopMs)) return;
            for (int k = h.first; k < h.first + h.count; ++k)
                if (me.action[k] == m) return;
            for (int k = 0; k < n; ++k)
                if (arr[k].move == m) return;
            double value = 0.0;
            for (int t = s ? w : 0; t < (s ? w + 1 : worlds); ++t) {
                for (int e = 0; e < 2; ++e) {
                    GameState st = scoutTree[scoutRoot[t]].state;
                    const JointMove &rival = scoutBook[1 - s].action[vs[t][e]];
                    Move all[4];
                    for (int i : {0, 1}) {
                        all[2 * s + i] = m.move[i];
                        all[2 - 2 * s + i] = rival.move[i];
                    }
                    st.applyMoves(ctx.track, all, ctx.collisionOrderXor);
                    double u = evalLeaf(ctx, st, solo, model);
                    value += (s ? 1.0 : (t ? alt : 1.0 - alt)) * (e ? part[t] : 1.0 - part[t]) *
                             (s ? -u : u);
                }
            }
            arr[n++] = {m, value};
        };

        int o[4];
        assignRoles(ctx.track, cur.state, s, o);
        bool danger[4];
        computeShieldDanger(cur.state, danger);
        for (int k : {0, 1}) {
            int j = o[k];
            const Pod &p = cur.state.pods[j], &enemy = cur.state.pods[o[2]];
            Vec2 cp = ctx.track.cp[p.nextCp], d = cp - podPos(p), dir = normalize(d), v = podVel(p);
            auto test = [&](Move a) {
                if (p.shieldCd && a.thrust != THRUST_SHIELD) a.thrust = 0;
                for (int id : {start, second}) {
                    JointMove m = me.action[id];
                    m.move[j & 1] = a;
                    tryOne(m);
                }
            };
            Vec2 next = (canCoastIntoCp(ctx.track, p, 4) && p.passedCp + 1 < ctx.track.totalCp)
                            ? ctx.track.cp[(p.nextCp + 1) % ctx.track.numCp]
                            : cp + ctx.track.segDir[p.nextCp] * 380.0;
            test(aimToward(p, next - v * 1.85, MAX_THRUST));
            test(aimToward(p, cp - v * 2.7, MAX_THRUST));
            if (k) {
                test(aimToward(p, podPos(enemy) + podVel(enemy) * 2.05 - v * 1.63, MAX_THRUST));
                test(aimToward(p, ctx.track.cp[enemy.nextCp] - v * 1.75, MAX_THRUST));
                const Pod &guard = cur.state.pods[o[3]];
                if (normSq(podPos(guard) - podPos(p)) < 30e6) {
                    test(aimToward(p, podPos(guard) + podVel(guard) * 1.35 - v * 1.45,
                                   mayCollideWithinTurn(p, guard, 310.0) ? THRUST_SHIELD : MAX_THRUST));
                }
            } else if (normSq(d) < 25e6) {
                for (int q : {-1, 1})
                    test(aimToward(p, cp + Vec2{dir.y, -dir.x} * (q * 515.0) - v * 1.77, MAX_THRUST));
            }
            double baseA = p.angleDeg < 0.0 ? fastAtan2(d.y, d.x) : p.angleRad;
            for (int q : {0, 18, -18, 9, -9, 4, -4}) {
                double b = baseA + q * DEG_TO_RAD;
                test(makeAimMove(p, b, MAX_THRUST));
                if (q % 18 == 0) {
                    if (danger[j]) test(makeAimMove(p, b, THRUST_SHIELD));
                    test(makeAimMove(p, b, 0));
                    test(makeAimMove(p, b, 100));
                    if (p.boostAvail && !p.shieldCd) test(makeAimMove(p, b, THRUST_BOOST));
                }
            }
        }
        auto better = [](const Option &a, const Option &b) { return a.quality > b.quality; };
        std::sort(arr, arr + n, better);
        int m = std::min(n, 7);
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < m; ++j) tryOne({arr[i].move.move[0], arr[j].move.move[1]});
        std::sort(arr, arr + n, better);
        int add = std::min(n, std::min(s ? 3 : 5, resN - h.count));
        if (!add) return;
        double mass = s ? 0.06 : 0.095;
        for (int i = h.first; i < h.first + h.count; ++i) me.prior[i] *= (1.0 - mass);
        for (int i = 0; i < add; ++i) {
            int a = h.first + h.count++;
            me.action[a] = arr[i].move;
            me.prior[a] = mass / add;
        }
        if (!s && worlds == 2) scoutTree[scoutRoot[1]].h[s] = h;
    }

    void runScout(const Context &ctx, const SoloReach &solo, const IModel &model,
                  const SolverConfig &cfg, double endMs) {
        scoutTree.clear();
        if (scoutTree.capacity() < 8192) scoutTree.reserve(8192);
        std::memset(scoutReserve, 0, sizeof(scoutReserve));
        for (int s : {0, 1}) {
            scoutInfo[s].clear();
            scoutBook[s].reset();
            scoutIndex[s].reset();
        }
        Public pub;
        pub.startFrom(ctx.state, ctx.podInput);
        scoutRoot[0] = scoutNewPath(ctx, ctx.state, pub, solo, model);
        double alt = ctx.altHypIdx < 0 ? 0.0 : static_cast<double>(ctx.altWeight);
        scoutRoot[1] = alt > 0.0 ? scoutNewPath(ctx, ctx.hyps[ctx.altHypIdx].state, pub, solo, model)
                                 : -1;
        int maxIters = cfg.fixedWork > 0 ? cfg.fixedWork : 100000;
        int hits = 0;
        bool tuned = false;
        int maxNodes = ctx.state.turn ? 28000 : 60000;
        double earlyCheckMs = endMs * 0.72;
        for (scoutIterations = 0;
             scoutIterations < maxIters && static_cast<int>(scoutTree.size()) < maxNodes;
             ++scoutIterations) {
            if (!cfg.fixedWork && !(scoutIterations & 7)) {
                double el = ctx.elapsed();
                if (el >= endMs) break;
                // Adaptive early handoff to Growing+CFR+ once root top-1 is decisively separated
                if (cfg.adaptiveBudget && ctx.state.turn && scoutIterations >= 256 &&
                    el >= earlyCheckMs && !(scoutIterations & 31)) {
                    seq::Set rh = scoutTree[scoutRoot[0]].h[0];
                    int totN = 0, b1 = -1, b2 = -1;
                    for (int i = rh.first; i < rh.first + rh.count; ++i) {
                        int ni = scoutInfo[0][i].n;
                        totN += ni;
                        if (b1 < 0 || ni > scoutInfo[0][b1].n) {
                            b2 = b1;
                            b1 = i;
                        } else if (b2 < 0 || ni > scoutInfo[0][b2].n) {
                            b2 = i;
                        }
                    }
                    if (totN >= 256 && b1 >= 0 && b2 >= 0 && scoutInfo[0][b2].n >= 4) {
                        double share1 = static_cast<double>(scoutInfo[0][b1].n) / totN;
                        double q1 = scoutInfo[0][b1].sum / scoutInfo[0][b1].n;
                        double q2 = scoutInfo[0][b2].sum / scoutInfo[0][b2].n;
                        if (share1 >= 0.85 && (q1 - q2) >= 0.08) break;
                    }
                }
            }
            if (cfg.enableTune && !tuned && scoutIterations >= 64 && !(scoutIterations & 15) &&
                (cfg.fixedWork ? scoutIterations >= std::min(448, cfg.fixedWork / 2)
                               : ctx.elapsed() >= endMs * 0.38)) {
                tuned = true;
                runScoutTune(ctx, solo, model, cfg, 0, 0, alt, std::min(endMs, ctx.elapsed() + 3.5));
                for (int t = 0; t < 1 + (alt > 0.0); ++t) {
                    runScoutTune(ctx, solo, model, cfg, 1, t, alt,
                                 std::min(endMs, ctx.elapsed() + 1.8));
                }
            }
            int w = (alt > 0.0 && alt * (scoutIterations + 1) > hits + 0.5) ? 1 : 0;
            hits += w;
            scoutVisit(ctx, solo, model, cfg, scoutRoot[w], 0, 0, w, 0);
        }
    }

    int scoutChild(int id, int a, int b) const {
        if (id < 0 || !a || !b) return -1;
        const auto &p = scoutTree[id];
        if (!p.h[0].count) return -1;
        int i = a - p.h[0].first, j = b - p.h[1].first;
        if (i < 0 || i >= p.h[0].count || j < 0 || j >= p.h[1].count) return -1;
        int k = p.link[i * kMenuCapacity + j];
        return k ? k : -1;
    }

    Menu scoutProposal(const Context &ctx, const SoloReach &solo, const IModel &model,
                       const SolverConfig &cfg, const Public &p, const GameState &g, int s,
                       int prev, int type, int d, int count) const {
        const auto &m = scoutBook[s];
        const auto &v = scoutInfo[s];
        if (!d || prev) {
            for (int k = m.head[prev]; k >= 0; k = m.record[k].next) {
                const auto &r = m.record[k];
                if (r.type != type || !r.obs.equal(p.obs)) continue;
                seq::Set h = r.h;
                Menu list;
                int ids[kMenuCapacity];
                for (int i = 0; i < h.count; ++i) {
                    int j = i, a = h.first + i;
                    while (j > 0 && v[ids[j - 1]].n < v[a].n) {
                        ids[j] = ids[j - 1];
                        --j;
                    }
                    ids[j] = a;
                }
                for (int i = 0; i < std::min(h.count, count); ++i) {
                    int a = ids[i];
                    double fee =
                        std::min(5.0, std::log((1.0 + v[ids[0]].n) / (1.0 + v[a].n)));
                    list.add(m.action[a], fee, kSrcScout, a);
                }
                return list;
            }
        }
        static const TeamCommitment kNoCommit{};
        const TeamCommitment &cm = (d == 0 && s == 0) ? ctx.commitment : kNoCommit;
        ProposerConfig nodeCfg = cfg.proposer;
        if (d > 0) { nodeCfg.contNet = nullptr; nodeCfg.contV3Net = nullptr; }
        return proposeMenu(ctx.track, p.view(s, g), s, count, solo, &model, cm, nodeCfg);
    }

    void linkPoint(int bundleId, const GrowPoint &pt) {
        GrowPoint copy = pt;
        if (bundleId >= 0) {
            auto &h = pool[bundleId];
            copy.next = h.first;
            h.first = static_cast<int>(points.size());
            ++h.length;
        }
        points.push_back(copy);
    }

    void splitBundle(const Context &ctx, const SoloReach &solo, const IModel &model,
                     const SolverConfig &cfg, int id, int count, int cap, int &horizon) {
        GrowBundle history = pool[id];
        int d = history.depth;
        pool[id].first = -1;
        horizon = std::max(horizon, d + 1);
        int peer = -1;
        auto menuFn = [&](const Public &pub, const GameState &gs, int s, int prevOrig, int type,
                          int dep, int cnt) {
            if (cfg.useScout) {
                return scoutProposal(ctx, solo, model, cfg, pub, gs, s, prevOrig, type, dep, cnt);
            }
            static const TeamCommitment kNoCommit{};
            const TeamCommitment &cm = (dep == 0 && s == 0) ? ctx.commitment : kNoCommit;
            ProposerConfig nodeCfg = cfg.proposer;
            if (dep > 0) { nodeCfg.contNet = nullptr; nodeCfg.contV3Net = nullptr; }
            return proposeMenu(ctx.track, pub.view(s, gs), s, cnt, solo, &model, cm, nodeCfg);
        };
        for (int n = history.first; n >= 0; n = points[n].next) {
            GrowPoint current = points[n];
            points[n].split = true;
            const auto &g = current.g;
            seq::Set a =
                mem[0].get(game.f[0], history.pub, g, 0, current.x, 0, d, count, menuFn, false);
            seq::Set b = mem[1].get(game.f[1], history.pub, g, 1, current.y, d ? 0 : current.label,
                                    d, count, menuFn, false);
            if (d == 0) firstSet = a;

            // Precompute post-accel AND collision-free landing once per action (O(n) instead of O(n^2)!)
            PreparedPod ready[2][kMenuCapacity][2];
            for (int s = 0; s < 2; ++s) {
                seq::Set h = s ? b : a;
                for (int i = 0; i < h.count; ++i) {
                    for (int k = 0; k < 2; ++k) {
                        ready[s][i][k] = preparePod(ctx.track, g.pods[2 * s + k],
                                                    mem[s].action[h.first + i].move[k]);
                    }
                }
            }
            double delta[kMenuCapacity * kMenuCapacity] = {};
            for (int i = 0; i < a.count; ++i) {
                for (int j = 0; j < b.count; ++j) {
                    GameState child;
                    stepFromPrepared(ctx.track, g, ready[0][i][0], ready[0][i][1], ready[1][j][0],
                                     ready[1][j][1], child, ctx.collisionOrderXor);
                    int r = a.first + i, c = b.first + j;
                    int sPath = cfg.useScout
                                    ? scoutChild(current.scoutPath, mem[0].origin[r], mem[1].origin[c])
                                    : -1;
                    double u = (sPath >= 0 && scoutTree[sPath].score.n > 0)
                                   ? (scoutTree[sPath].score.sum / scoutTree[sPath].score.n)
                                   : evalLeaf(ctx, child, solo, model);
                    if (!child.terminal && cfg.trustWeight > 0.0) {
                        double diff = mem[1].charge[c] - mem[0].charge[r];
                        u = clampD(u + (1.0 - 0.88 * u * u) * cfg.trustWeight * diff, -1.0, 1.0);
                    }
                    delta[i * kMenuCapacity + j] = u - current.base;
                    int next = -1;
                    if (!child.terminal && d + 1 < cap) {
                        Public pub;
                        pub.advanceFrom(ctx.track, history.pub, child);
                        next = peer;
                        while (next >= 0 && !pub.obs.equal(pool[next].pub.obs))
                            next = pool[next].peer;
                        if (next < 0) {
                            next = static_cast<int>(pool.size());
                            pool.push_back({pub, d + 1, -1, peer, 0, 0.0});
                            peer = next;
                        }
                    }
                    linkPoint(next, {child, r, c, -1, 0, current.weight, u, false, sPath});
                }
            }
            game.factor(a, b, current.weight, delta, kMenuCapacity);
        }
    }

    void scheduleBundles(int batch) {
        game.init();
        for (int i = 0; i < 8; ++i) game.step();
        game.check();
        const auto &x = game.f[0].mean;
        const auto &y = game.f[1].mean;
        for (int s : {0, 1}) game.f[s].reply(br[s]);
        order.clear();
        for (int k = 1; k < static_cast<int>(pool.size()); ++k) {
            auto &h = pool[k];
            if (h.first < 0) continue;
            double w = 0.0;
            for (int t = h.first; t >= 0; t = points[t].next) {
                const auto &pt = points[t];
                int i = pt.x, j = pt.y;
                double l = x[i], r = y[j], a = mem[0].prior[i], b = mem[1].prior[j];
                double mass = l * r + 0.18 * (l * br[1][j] + r * br[0][i]) +
                              0.06 * (a * r + b * l + a * b);
                w += pt.weight * mass * (1.0 - 0.66 * pt.base * pt.base);
            }
            if (w > 1e-14) {
                h.priority = w / std::sqrt(static_cast<double>(h.length));
                order.push_back(k);
            }
        }
        int end = std::min(batch, static_cast<int>(order.size()));
        std::partial_sort(order.begin(), order.begin() + end, order.end(), [&](int i, int j) {
            return pool[i].priority == pool[j].priority ? i < j
                                                        : pool[i].priority > pool[j].priority;
        });
        order.resize(end);
    }

    // Fast <1 ms certified 1-ply Duel fallback using V123's exact matrix minimax solver.
    JointMove solveDuelFallback(const Context &ctx, const SoloReach &solo, const IModel &model,
                                const SolverConfig &cfg, Forecast &out) {
        Public pub;
        pub.startFrom(ctx.state, ctx.podInput);
        static const TeamCommitment kNoCommit{};
        Menu ma = proposeMenu(ctx.track, pub.view(0, ctx.state), 0, 8, solo, &model,
                              ctx.commitment, cfg.proposer);
        Menu mb = proposeMenu(ctx.track, pub.view(1, ctx.state), 1, 8, solo, &model,
                              kNoCommit, cfg.proposer);
        PreparedPod pa[kMenuCapacity][2], pb[kMenuCapacity][2];
        for (int i = 0; i < ma.n; ++i)
            for (int k = 0; k < 2; ++k)
                pa[i][k] = preparePod(ctx.track, ctx.state.pods[k], ma.item[i].move[k]);
        for (int j = 0; j < mb.n; ++j)
            for (int k = 0; k < 2; ++k)
                pb[j][k] = preparePod(ctx.track, ctx.state.pods[2 + k], mb.item[j].move[k]);

        duel::MatrixGame mg;
        mg.m = ma.n;
        mg.n = mb.n;
        for (int i = 0; i < ma.n; ++i) {
            for (int j = 0; j < mb.n; ++j) {
                GameState ch;
                stepFromPrepared(ctx.track, ctx.state, pa[i][0], pa[i][1], pb[j][0], pb[j][1], ch,
                                 ctx.collisionOrderXor);
                mg.a[i][j] = evalLeaf(ctx, ch, solo, model);
            }
        }
        duel::Solution sol = mg.solve();
        out.usedDuelFallback = true;
        out.n = ma.n;
        out.depth = 1;
        out.r.lo = sol.lo;
        out.r.hi = sol.hi;
        out.r.value = 0.5 * (sol.lo + sol.hi);
        for (int i = 0; i < ma.n; ++i) {
            out.row[i] = ma.item[i];
            out.p[i] = sol.x[i];
        }
        return sampleFromForecast(out);
    }

    JointMove sampleFromForecast(Forecast &out) {
        rngState ^= rngState << 13;
        rngState ^= rngState >> 17;
        rngState ^= rngState << 5;
        double d = rngState * 0x1p-32;
        out.selected = 0;
        for (int i = 0; i < out.n; ++i) {
            if (out.p[i] > 0.0) {
                out.selected = i;
                d -= out.p[i];
                if (d <= 0.0) break;
            }
        }
        return out.row[out.selected];
    }

    // Main turn entry point: returns joint move and updates explicit cross-turn commitment.
    JointMove decide(Context &ctx, const SoloReach &solo, const IModel &model,
                     const SolverConfig &cfg, Forecast &out) {
        out = {};
        if (cfg.useCleanFinish) {
            JointMove winMove{};
            if (cleanFinish(ctx, winMove) || cleanFinish2Turn(ctx, winMove)) {
                out.usedCleanFinish = true;
                out.n = 1;
                out.row[0] = winMove;
                out.p[0] = 1.0;
                out.r.lo = out.r.hi = out.r.value = 1.0;
                return winMove;
            }
        }

        double budget = ctx.state.turn ? cfg.ordinaryMs : cfg.openingMs;
        if (cfg.useScout) {
            double sFrac = cfg.scoutFraction;
            if (cfg.adaptiveBudget && ctx.state.turn) {
                bool sharpContact = ctx.state.timeout[0] <= 15 || ctx.state.timeout[1] <= 15;
                for (int i = 0; i < 2 && !sharpContact; ++i)
                    for (int j = 2; j < 4; ++j)
                        if (mayCollideWithinTurn(ctx.state.pods[i], ctx.state.pods[j], 450.0))
                            sharpContact = true;
                // Under immediate contact / clock tension, shift ~12% more budget to Growing+CFR+
                if (sharpContact) sFrac = std::min(sFrac, 0.74);
            }
            runScout(ctx, solo, model, cfg, budget * sFrac);
            out.scoutIters = scoutIterations;
        }

        int horizon = 0;
        int cap = std::min(MAX_TURNS - ctx.state.turn, cfg.growMaxDepth);
        game.reset();
        for (auto &m : mem) m.reset();
        pool.clear();
        points.clear();
        if (pool.capacity() < 4096) {
            pool.reserve(4096);
            points.reserve(4096);
        }
        Public pub;
        pub.startFrom(ctx.state, ctx.podInput);
        pool.push_back({pub, 0, -1, -1, 0, 0.0});
        double alt = ctx.altHypIdx < 0 ? 0.0 : static_cast<double>(ctx.altWeight);
        if (alt > 0.0) {
            linkPoint(0, {ctx.hyps[ctx.altHypIdx].state, 0, 0, -1, 1, alt, 0.0, false,
                          cfg.useScout ? scoutRoot[1] : -1});
        }
        linkPoint(0, {ctx.state, 0, 0, -1, 0, 1.0 - alt, 0.0, false,
                      cfg.useScout ? scoutRoot[0] : -1});

        int rootCount = cfg.useScout ? (ctx.state.turn ? 6 : 8) : (ctx.state.turn ? 9 : 12);
        splitBundle(ctx, solo, model, cfg, 0, rootCount, cap, horizon);

        double freeze = budget * (cfg.useScout ? (ctx.state.turn ? 0.93 : 0.96)
                                               : (ctx.state.turn ? 0.78 : 0.85));
        int maxPoints = cfg.useScout ? (cfg.fixedWork ? 550 : (ctx.state.turn ? 850 : 2800))
                                     : (cfg.fixedWork ? 1850 : (ctx.state.turn ? 6000 : 18000));
        int waves = ctx.state.turn ? cfg.growWaves : cfg.growWaves + 8;

        for (int round = 0; round < waves; ++round) {
            if ((!cfg.fixedWork && ctx.elapsed() >= freeze) ||
                static_cast<int>(points.size()) >= maxPoints) {
                break;
            }
            scheduleBundles(std::min(4 + round * 3, ctx.state.turn ? 22 : 48));
            int done = 0;
            for (int i : order) {
                auto &h = pool[i];
                int n = cfg.useScout ? (h.depth == 1 ? 3 : cfg.growBranch)
                                     : (h.depth == 1 ? 5 : (h.depth == 2 ? 4 : cfg.growBranch));
                int cost = h.length * n * n;
                if (cost + static_cast<int>(points.size()) > maxPoints || cost > 550) continue;
                if (!cfg.fixedWork && ctx.elapsed() + 0.009 * cost > freeze) break;
                splitBundle(ctx, solo, model, cfg, i, n, cap, horizon);
                ++done;
            }
            if (!done) break;
        }
        for (const auto &pt : points) {
            if (!pt.split) game.record(pt.x, pt.y, pt.weight, pt.base, !pt.g.terminal);
        }

        game.init();
        int maxRounds = cfg.fixedWork > 0 ? cfg.fixedWork : cfg.cfrRounds;
        for (int k = 0; k < maxRounds; ++k) {
            game.step();
            if (!(k % 4) || k + 1 == maxRounds) {
                game.check();
                if (game.sol.hi - game.sol.lo < 0.00015) break;
            }
            if (!cfg.fixedWork && ctx.elapsed() >= budget - (game.leaves.size() > 12000 ? 6.0 : 1.0)) {
                game.check();
                break;
            }
        }
        game.certify();
        const auto &v = game.sol;
        bool validSol = (v.lo <= v.value + 1e-7 && v.value <= v.hi + 1e-7 &&
                         v.hi <= 1.000001 && v.lo >= -1.000001 && firstSet.count > 0);
        if (!validSol) {
            return solveDuelFallback(ctx, solo, model, cfg, out);
        }

        out.r = v;
        out.depth = horizon;
        out.n = firstSet.count;
        out.leaves = static_cast<int>(game.leaves.size());
        out.terms = static_cast<int>(game.terms.size());
        for (int i = 0; i < firstSet.count; ++i) {
            out.row[i] = mem[0].action[firstSet.first + i];
            out.p[i] = game.f[0].best[firstSet.first + i];
        }
        JointMove chosen = sampleFromForecast(out);

        // Update explicit cross-turn TeamCommitment for next turn
        int ord[4];
        assignRoles(ctx.track, ctx.state, 0, ord);
        for (int k = 0; k < 2; ++k) {
            auto &cm = ctx.commitment.pod[k];
            bool isLead = (k == ord[0]);
            bool sameRole = cm.valid && ((isLead && cm.roleRun > 0.5f) ||
                                         (!isLead && cm.roleIntercept > 0.5f));
            cm.roleRun = isLead ? 1.0f : 0.0f;
            cm.roleIntercept = isLead ? 0.0f : 1.0f;
            cm.commitAge = sameRole ? std::min(30, cm.commitAge + 1) : 1;
            cm.goalWorld = isLead ? ctx.track.cp[ctx.state.pods[k].nextCp]
                                  : ctx.track.cp[ctx.state.pods[ord[2]].nextCp];
            cm.valid = true;
        }
        return chosen;
    }
};

} // namespace mpr
