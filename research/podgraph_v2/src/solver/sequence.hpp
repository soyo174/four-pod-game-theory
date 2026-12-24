#pragma once
// L4 Sequence-Form Zero-Sum Extensive-Form Game Solver (from v124/sequence.hpp).
// Pure information-set CFR+ with exact best-response duality bounds (lo <= value <= hi).
#include <algorithm>
#include <cmath>
#include <vector>

namespace mpr::seq {

constexpr int kMaxStages = 36;

struct Set {
    int parent = 0, first = 0, count = 0, depth = 0;
};

using Vec = std::vector<double>;

struct Flow {
    std::vector<Set> sets;
    int n = 1; // coordinate 0 is the empty sequence, always realized
    Vec policy, regret, real, mean, grad, best;
    double lost[kMaxStages] = {};

    void reset() {
        sets.clear();
        n = 1;
    }

    Set add(int parent, int k, int depth) {
        Set h{parent, n, k, depth};
        sets.push_back(h);
        n += k;
        return h;
    }

    void init() {
        policy.resize(n);
        regret.assign(n, 0.0);
        real.assign(n, 0.0);
        mean.assign(n, 0.0);
        best.assign(n, 0.0);
        grad.resize(n);
        real[0] = policy[0] = 1.0;
        for (auto h : sets) {
            for (int a = h.first; a < h.first + h.count; ++a) {
                policy[a] = 1.0 / h.count;
                real[a] = real[h.parent] * policy[a];
            }
        }
    }

    void improve() {
        for (int i = static_cast<int>(sets.size()) - 1; i >= 0; --i) {
            const auto &h = sets[i];
            double ev = 0.0, sum = 0.0;
            for (int j = h.first; j < h.first + h.count; ++j) ev += policy[j] * grad[j];
            grad[h.parent] += ev;
            for (int j = h.first; j < h.first + h.count; ++j) {
                regret[j] = std::max(0.0, regret[j] + (grad[j] - ev));
                sum += regret[j];
            }
            for (int j = h.first; j < h.first + h.count; ++j) {
                policy[j] = sum > 1e-13 ? regret[j] / sum : 1.0 / h.count;
            }
        }
        for (auto h : sets) {
            for (int a = h.first; a < h.first + h.count; ++a) {
                real[a] = real[h.parent] * policy[a];
            }
        }
    }

    void average(double rate) {
        for (int i = 0; i < n; ++i) mean[i] += rate * (real[i] - mean[i]);
    }

    double response(const Vec *z = nullptr) {
        if (z) {
            for (double &v : lost) v = 0.0;
        }
        for (int i = static_cast<int>(sets.size()) - 1; i >= 0; --i) {
            const auto &h = sets[i];
            double v = grad[h.first];
            for (int a = h.first + 1; a < h.first + h.count; ++a) v = std::max(v, grad[a]);
            grad[h.parent] += v;
            if (z && h.depth < kMaxStages) {
                for (int a = h.first; a < h.first + h.count; ++a) {
                    lost[h.depth] += (*z)[a] * (v - grad[a]);
                }
            }
        }
        return grad[0];
    }

    void reply(Vec &out) const {
        out.assign(n, 0.0);
        out[0] = 1.0;
        for (auto h : sets) {
            if (out[h.parent] > 0.0) {
                int pick = h.first;
                for (int i = h.first + 1; i < h.first + h.count; ++i) {
                    if (grad[i] > grad[pick]) pick = i;
                }
                out[pick] = 1.0;
            }
        }
    }
};

struct Term {
    int i, j;
    double c;
};

struct Leaf {
    int i, j;
    double weight, score;
    bool cut;
};

struct Result {
    int rounds = 0;
    double lo = -1e30, hi = 1e30, value = 0.0, openLo = -1e30, openHi = 1e30, cutMass = 0.0;
};

struct Game {
    Flow f[2];
    std::vector<Term> terms;
    std::vector<Leaf> leaves;
    Result sol;
    int blocks = 0, pruned = 0;

    void reset() {
        f[0].reset();
        f[1].reset();
        terms.clear();
        leaves.clear();
        sol = {};
        blocks = pruned = 0;
    }

    void emit(int i, int j, double v) {
        if (v != 0.0)
            terms.push_back({i, j, v});
        else
            ++pruned;
    }

    void record(int i, int j, double p, double v, bool cut) {
        leaves.push_back({i, j, p, v, cut});
    }

    void factor(Set a, Set b, double p, const double *m, int stride) {
        ++blocks;
        double base = m[0];
        emit(a.parent, b.parent, p * base);
        for (int j = 1; j < b.count; ++j) emit(a.parent, b.first + j, p * (m[j] - base));
        for (int i = 1; i < a.count; ++i) {
            double v = m[i * stride];
            emit(a.first + i, b.parent, p * (v - base));
            for (int j = 1; j < b.count; ++j) {
                emit(a.first + i, b.first + j, p * ((m[i * stride + j] - v) - (m[j] - base)));
            }
        }
    }

    void init() {
        sol = {};
        f[0].init();
        f[1].init();
    }

    void gradient(int sign, const Vec &other, bool envelope = false) {
        auto &d = f[sign].grad;
        std::fill(d.begin(), d.end(), 0.0);
        if (envelope) {
            for (const auto &t : leaves) {
                d[sign ? t.j : t.i] +=
                    t.weight * other[sign ? t.i : t.j] * (t.cut ? 1.0 : (sign ? -t.score : t.score));
            }
        } else if (!sign) {
            for (const auto &t : terms) d[t.i] += t.c * other[t.j];
        } else {
            for (const auto &t : terms) d[t.j] -= t.c * other[t.i];
        }
    }

    void step() {
        double rate = 2.0 / (++sol.rounds + 1.0);
        for (int s = 0; s < 2; ++s) {
            gradient(s, f[1 - s].real);
            f[s].improve();
            f[s].average(rate);
        }
    }

    void check() {
        gradient(0, f[1].mean);
        double hi = f[0].response();
        gradient(1, f[0].mean);
        double lo = -f[1].response();
        if (lo > sol.lo) {
            sol.lo = lo;
            f[0].best = f[0].mean;
        }
        if (hi < sol.hi) {
            sol.hi = hi;
            f[1].best = f[1].mean;
        }
    }

    void certify() {
        auto &x = f[0].best, &y = f[1].best;
        gradient(0, y);
        sol.hi = f[0].response(&x);
        gradient(1, x);
        sol.lo = -f[1].response(&y);
        sol.value = sol.cutMass = 0.0;
        for (const auto &t : leaves) {
            double p = x[t.i] * y[t.j] * t.weight;
            sol.value += p * t.score;
            if (t.cut) sol.cutMass += p;
        }
        gradient(0, y, true);
        sol.openHi = f[0].response();
        gradient(1, x, true);
        sol.openLo = -f[1].response();
    }
};

} // namespace mpr::seq
