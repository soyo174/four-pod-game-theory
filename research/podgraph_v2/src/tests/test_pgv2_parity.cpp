// Exact PyTorch vs C++ Parity Checker for PodGraphV2Backend (.pgv2 + .prepv2)
#include "../proposer/podgraph_v2_backend.hpp"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>

using namespace mpr;

#pragma pack(push, 1)
struct SampleV2 {
    uint32_t gameId;
    uint16_t turn;
    uint8_t split, side, isFull, wdlClass, piValid, hasPlanGt;
    float qRoot;
    float xPod[4][V2_POD_DIM];
    float xPair[V2_NUM_PAIRS][V2_PAIR_DIM];
    int8_t slotGroup[98];
    float piGroup[98];
    float planGt[4][12];
    float auxGt[12];
    uint16_t auxValid, pad0;
};
#pragma pack(pop)

int main(int argc, char **argv) {
    if (argc < 4) {
        std::fprintf(stderr, "Usage: test_pgv2_parity <weights.pgv2> <data.prepv2> <N>\n");
        return 1;
    }
    PodGraphV2Backend net;
    if (!net.loadBinary(argv[1])) {
        std::fprintf(stderr, "Failed to load %s\n", argv[1]);
        return 2;
    }
    std::ifstream ifs(argv[2], std::ios::binary);
    if (!ifs) {
        std::fprintf(stderr, "Failed to open %s\n", argv[2]);
        return 2;
    }
    char hdr[20];
    ifs.read(hdr, 20);
    int n = std::atoi(argv[3]);
    for (int i = 0; i < n; ++i) {
        SampleV2 s{};
        if (!ifs.read(reinterpret_cast<char *>(&s), sizeof(SampleV2))) break;
        float h[4][96], eTeam[2][96];
        net.runBackbone(s.xPod, s.xPair, h, eTeam);
        float v = net.evalValueFromTeams(eTeam, s.xPod[0][49]);

        // Also compute team 0 intent, plan[0], and pol_01[0..49]
        const int H = net.cfg.H, I = net.cfg.intentDim;
        float z0[32] = {};
        net.linIntent.forward(eTeam[0], z0);
        for (int k = 0; k < I; ++k) z0[k] = hardSwish(z0[k]);

        float plans[2][V2_PLAN_DIM] = {};
        for (int p = 0; p < 2; ++p) {
            float pin[128] = {}, ph[32] = {};
            for (int k = 0; k < H; ++k) pin[k] = h[p][k];
            for (int k = 0; k < I; ++k) pin[H + k] = z0[k];
            net.linPlan1.forward(pin, ph);
            for (int k = 0; k < net.cfg.planHidden; ++k) ph[k] = hardSwish(ph[k]);
            net.linPlan2.forward(ph, plans[p]);
        }
        float polIn[384] = {}, polHid[96] = {}, pol01[50] = {};
        int pos = 0;
        for (int k = 0; k < H; ++k) polIn[pos++] = eTeam[0][k];
        for (int k = 0; k < I; ++k) polIn[pos++] = z0[k];
        for (int k = 0; k < H; ++k) polIn[pos++] = h[0][k];
        for (int k = 0; k < H; ++k) polIn[pos++] = h[1][k];
        for (int k = 0; k < V2_PLAN_DIM; ++k) polIn[pos++] = plans[0][k];
        for (int k = 0; k < V2_PLAN_DIM; ++k) polIn[pos++] = plans[1][k];
        net.linPol1.forward(polIn, polHid);
        for (int k = 0; k < net.cfg.polHidden; ++k) polHid[k] = hardSwish(polHid[k]);
        net.linPol2.forward(polHid, pol01);

        std::printf("%.7f %.7f %.7f %.7f %.7f\n", v, plans[0][0], plans[0][4], pol01[0], pol01[1]);
    }
    return 0;
}
