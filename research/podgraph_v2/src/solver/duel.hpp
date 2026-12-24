#pragma once
// L4 Exact 1-Ply Zero-Sum Matrix Minimax Solver (from v123/duel.hpp).
// Used as a <1 ms certified fallback whenever multi-turn Growing runs out of budget,
// or for exact 1-step minimax evaluation at the root.
#include <algorithm>
#include <cmath>

namespace mpr::duel {

constexpr int kMaxMatrix = 24;

struct Solution {
    double x[kMaxMatrix] = {};
    double y[kMaxMatrix] = {};
    double lo = 0.0, hi = 0.0;
    int rounds = 0, pivots = 0, merges = 0;
};

struct MatrixGame {
    int m = 0, n = 0;
    double a[kMaxMatrix][kMaxMatrix] = {};

    bool restricted(Solution &r, int *rows, int h, int *cols, int w) const {
        double d[kMaxMatrix + 1][kMaxMatrix + 1] = {};
        int b[kMaxMatrix], v[kMaxMatrix];
        for (int i = 0; i < h; ++i) {
            b[i] = w + i;
            for (int j = 0; j < w; ++j) d[i][j] = 3.0 + a[rows[i]][cols[j]];
            d[i][w] = 1.0;
        }
        for (int j = 0; j < w; ++j) {
            v[j] = j;
            d[h][j] = -1.0;
        }
        for (;;) {
            int q = -1, p = -1;
            for (int j = 0; j < w; ++j) {
                if (d[h][j] < -1e-10 &&
                    (q < 0 || (r.pivots < 180 ? d[h][j] < d[h][q] : v[j] < v[q]))) {
                    q = j;
                }
            }
            if (q < 0) break;
            if (++r.pivots > 1200) return false;
            double low = 1e30;
            for (int i = 0; i < h; ++i) {
                if (d[i][q] > 1e-11) {
                    double ratio = d[i][w] / d[i][q];
                    if (ratio < low - 1e-11 ||
                        (std::fabs(ratio - low) < 1e-11 && (p < 0 || b[i] < b[p]))) {
                        low = ratio;
                        p = i;
                    }
                }
            }
            if (p < 0) return false;
            double t = 1.0 / d[p][q];
            d[p][q] = 1.0;
            for (int j = 0; j <= w; ++j) d[p][j] *= t;
            for (int i = 0; i <= h; ++i) {
                if (i != p) {
                    double f = d[i][q];
                    d[i][q] = 0.0;
                    for (int j = 0; j <= w; ++j) d[i][j] -= f * d[p][j];
                }
            }
            std::swap(b[p], v[q]);
        }
        double X = 0.0, Y = 0.0;
        for (int j = 0; j < w; ++j) {
            if (v[j] >= w) X += (r.x[rows[v[j] - w]] = std::max(0.0, d[h][j]));
        }
        for (int i = 0; i < h; ++i) {
            if (b[i] < w) Y += (r.y[cols[b[i]]] = std::max(0.0, d[i][w]));
        }
        if (!(X > 0.0 && X < 2.0 && Y > 0.0 && Y < 2.0)) return false;
        for (int i = 0; i < m; ++i) r.x[i] /= X;
        for (int j = 0; j < n; ++j) r.y[j] /= Y;
        return true;
    }

    void bounds(Solution &r, int &bi, int &bj) const {
        r.lo = 1e20;
        r.hi = -1e20;
        double c[kMaxMatrix] = {};
        for (int i = 0; i < m; ++i) {
            double t = 0.0;
            for (int j = 0; j < n; ++j) {
                t += a[i][j] * r.y[j];
                c[j] += a[i][j] * r.x[i];
            }
            if (t > r.hi) {
                r.hi = t;
                bi = i;
            }
        }
        for (int j = 0; j < n; ++j) {
            if (c[j] < r.lo) {
                r.lo = c[j];
                bj = j;
            }
        }
    }

    Solution solve(int bi = 0, int bj = 0) const {
        int rep[2][kMaxMatrix], idx[2][kMaxMatrix], k[2] = {};
        bool active[2][kMaxMatrix] = {};
        Solution best{};
        int rounds = 0, pivots = 0, merges = 0;
        for (int s = 0; s < 2; ++s) {
            int h = s ? n : m, w = s ? m : n;
            auto score = [&](int i, int j) { return s ? -a[j][i] : a[i][j]; };
            for (int i = 0; i < h; ++i) {
                rep[s][i] = i;
                for (int u = 0; u < h; ++u) {
                    if (u == i) continue;
                    double t = score(u, 0) - score(i, 0);
                    if (t < 0.0 || (!t && u > i)) continue;
                    int j = 1;
                    while (j < w && score(u, j) - score(i, j) == t) ++j;
                    if (j == w) {
                        rep[s][i] = u;
                        ++merges;
                        break;
                    }
                }
            }
        }
        for (;;) {
            bool add = false;
            for (int s = 0; s < 2; ++s) {
                int i = s ? bj : bi;
                while (i != rep[s][i]) i = rep[s][i];
                if (!active[s][i]) {
                    idx[s][k[s]++] = i;
                    active[s][i] = true;
                    add = true;
                }
            }
            if (!add) break;
            Solution cur{};
            cur.pivots = pivots;
            if (!restricted(cur, idx[0], k[0], idx[1], k[1])) {
                if (rounds) break;
                cur = Solution{};
                cur.x[bi] = cur.y[bj] = 1.0;
            }
            pivots = cur.pivots;
            bounds(cur, bi, bj);
            if (!rounds || cur.hi - cur.lo < best.hi - best.lo) best = cur;
            ++rounds;
            if (best.hi - best.lo < 1e-8 || pivots >= 1200) break;
        }
        best.rounds = rounds;
        best.pivots = pivots;
        best.merges = merges;
        return best;
    }
};

} // namespace mpr::duel
