// Standalone 0.06ms Plan-Conditioned Continuous Combat RL v3 Bot (with cross-turn commitment!)
#include "../core/belief.hpp"
#include "../proposer/continuous_policy_v3.hpp"
#include <cstdio>
#include <cstring>

int main(int argc, char **argv) {
    using namespace mpr;
#define MPR_STR_IMPL(x) #x
#define MPR_STR(x) MPR_STR_IMPL(x)
#ifdef MPR_PGC3_WEIGHTS
    const char *weightsPath = MPR_STR(MPR_PGC3_WEIGHTS);
#else
    const char *weightsPath = nullptr;
#endif
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--weights") && i + 1 < argc) weightsPath = argv[++i];
    }
    ContinuousPolicyV3Net net;
    if (!weightsPath || !net.loadPgc3(weightsPath)) {
        std::fprintf(stderr, "Failed to load .pgc3 weights: %s\n", weightsPath ? weightsPath : "(null)");
        return 2;
    }

    int laps = 0, cpCount = 0;
    if (std::scanf("%d%d", &laps, &cpCount) != 2 || cpCount < 2 || cpCount > MAX_CHECKPOINTS) return 0;
    int coords[MAX_CHECKPOINTS * 2] = {};
    for (int i = 0; i < 2 * cpCount; ++i) {
        if (std::scanf("%d", &coords[i]) != 1) return 0;
    }
    Context ctx;
    ctx.initMatch(laps, cpCount, coords);
    ContinuousPolicyV3State mem;
    mem.reset();

    for (int turn = 1;; ++turn) {
        int raw[4][6] = {};
        uint64_t startNs = 0;
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 6; ++j) {
                if (std::scanf("%d", &raw[i][j]) != 1) return 0;
                if (i == 0 && j == 0) startNs = nowNs();
            }
        }
        ctx.setTurnInput(turn, raw, startNs);
        ctx.reconcileTurn(turn);

        JointMove act = net.decide(ctx.track, ctx.state, 0, &mem);
        for (int k = 0; k < 2; ++k) {
            Move m = ctx.lastOwnMoves[k] = act.move[k];
            std::printf("%d %d ", static_cast<int>(m.targetX), static_cast<int>(m.targetY));
            if (m.thrust == THRUST_SHIELD) std::puts("SHIELD");
            else if (m.thrust == THRUST_BOOST) std::puts("BOOST");
            else std::printf("%d\n", m.thrust);
        }
        std::fflush(stdout);
    }
    return 0;
}
