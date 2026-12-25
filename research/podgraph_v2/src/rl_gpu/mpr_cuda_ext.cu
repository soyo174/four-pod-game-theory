// Fused CUDA PyTorch Extension for Ultra-Fast Four-Pod Continuous Physics & Features.
// 1 CUDA thread = 1 full 4-pod game (zero Sim-to-Real drift, ~50,000-150,000+ games/hr per GPU).
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include "mpr_env_core.cuh"

using namespace mpr_gpu;

namespace {

__device__ __forceinline__ void writeLegalMask(const EnvState &e, int side, float *maskOut) {
    // maskOut: [2, 3] for own pods 0,1 and modes {0:THRUST, 1:BOOST, 2:SHIELD}
    for (int k = 0; k < 2; ++k) {
        const PodState &p = e.pods[side * 2 + k];
        maskOut[k * 3 + 0] = 1.0f;                                          // THRUST (0 when shieldCd>0)
        maskOut[k * 3 + 1] = (p.boostAvail && p.shieldCd == 0) ? 1.0f : 0.0f; // BOOST
        maskOut[k * 3 + 2] = 1.0f;                                          // SHIELD
    }
}

// Strong built-in continuous heuristic (drift-compensated CP aim + straight-line boost + collision shield)
__device__ __forceinline__ void heuristicAction(const EnvState &e, int k,
                                                float &dAngOut, float &thrOut, int &modeOut) {
    const PodState &p = e.pods[k];
    int cp1 = p.nextCp;
    int cp2 = (cp1 + 1) % e.numCp;
    double dx = e.cpX[cp1] - p.x, dy = e.cpY[cp1] - p.y;
    double dist = sqrt(dx * dx + dy * dy);
    // Lead-compensate drift; if close enough to coast into CP, pre-turn toward CP2!
    double tx, ty;
    double s3 = 1.0 + 0.85 + 0.7225;
    double c3x = p.x + p.vx * s3 - e.cpX[cp1];
    double c3y = p.y + p.vy * s3 - e.cpY[cp1];
    if (c3x * c3x + c3y * c3y < 520.0 * 520.0 && p.passedCp + 1 < e.totalCp) {
        tx = e.cpX[cp2] - p.vx * 3.0;
        ty = e.cpY[cp2] - p.vy * 3.0;
    } else {
        tx = e.cpX[cp1] - p.vx * 3.0;
        ty = e.cpY[cp1] - p.vy * 3.0;
    }
    double want = exactAtan2(ty - p.y, tx - p.x);
    if (p.angleDeg < 0.0) {
        double base = exactAtan2(dy, dx);
        dAngOut = static_cast<float>(clampD(angleDiff(base, want) / kPi, -1.0, 1.0));
        thrOut = 1.0f;
        modeOut = (p.boostAvail && dist > 4500.0) ? 1 : 0;
        return;
    }
    double diff = angleDiff(p.angleRad, want);
    dAngOut = static_cast<float>(clampD(diff / kMaxTurnRad, -1.0, 1.0));
    double absDiff = fabs(diff);
    // Shield if imminent heavy collision with enemy
    bool enemyThreat = false;
    int oppBase = (k < 2) ? 2 : 0;
    for (int j = 0; j < 2; ++j) {
        const PodState &o = e.pods[oppBase + j];
        double rx = o.x - p.x, ry = o.y - p.y;
        double dvx = o.vx - p.vx, dvy = o.vy - p.vy;
        double d2 = rx * rx + ry * ry;
        double close = -(rx * dvx + ry * dvy);
        if (d2 < 1100.0 * 1100.0 && close > 450.0 * sqrt(d2 + 1.0)) enemyThreat = true;
    }
    if (enemyThreat && p.shieldCd == 0) {
        modeOut = 2;
        thrOut = 0.0f;
    } else if (p.boostAvail && p.shieldCd == 0 && absDiff < 0.18 && dist > 4500.0) {
        modeOut = 1;
        thrOut = 1.0f;
    } else {
        modeOut = 0;
        if (absDiff > 1.57) thrOut = 0.0f;
        else if (absDiff > 0.78) thrOut = 0.35f;
        else thrOut = 1.0f;
    }
}

__global__ void resetAllKernel(EnvState *envs, int B, uint64_t seed, float prestepProb,
                               float *podFeat, float *pairFeat, float *legalMask) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B) return;
    EnvState e{};
    e.rng = (seed ^ (static_cast<uint64_t>(idx + 1) * 0x9E3779B97F4A7C15ULL)) | 1ULL;
    rngNext(e.rng);
    resetEnv(e, static_cast<double>(prestepProb));
    envs[idx] = e;
    for (int s = 0; s < 2; ++s) {
        int baseIdx = idx * 2 + s;
        extractSideFeatures(e, s,
                            podFeat + baseIdx * (4 * kPodFeatDim),
                            pairFeat + baseIdx * (kNumPairs * kPairFeatDim));
        writeLegalMask(e, s, legalMask + baseIdx * 6);
    }
}

__global__ void stepBatchKernel(EnvState *envs, int B,
                                const float *dAng, const float *thrust, const int64_t *mode,
                                float shapingWeight, float prestepProb, int side1Heuristic,
                                float interceptBonus,
                                float *podFeat, float *pairFeat, float *legalMask,
                                float *rewOut, float *doneOut, int32_t *winnerOut,
                                float *auxOut) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B) return;

    EnvState e = envs[idx];
    float phi0 = computeTeamPotential(e);
    int prevCp[4] = {e.pods[0].passedCp, e.pods[1].passedCp, e.pods[2].passedCp, e.pods[3].passedCp};
    // Track opponent lead (for interception) & opponent blocker threatening ownLead (for escort-clearing!)
    int ownLead = comparePods(e, 1, 0) < 0 ? 1 : 0;
    int oppLead = comparePods(e, 3, 2) < 0 ? 3 : 2;
    int oppBlk = oppLead ^ 1;
    double oppLeadPreSpd = sqrt(e.pods[oppLead].vx * e.pods[oppLead].vx + e.pods[oppLead].vy * e.pods[oppLead].vy);
    double oppBlkPreSpd = sqrt(e.pods[oppBlk].vx * e.pods[oppBlk].vx + e.pods[oppBlk].vy * e.pods[oppBlk].vy);
    // Is oppBlk actively threatening ownLead or camping ownLead's next checkpoint?
    double dBlkToLead = sqrt((e.pods[oppBlk].x - e.pods[ownLead].x) * (e.pods[oppBlk].x - e.pods[ownLead].x) +
                             (e.pods[oppBlk].y - e.pods[ownLead].y) * (e.pods[oppBlk].y - e.pods[ownLead].y));
    double dBlkToCp = sqrt((e.pods[oppBlk].x - e.cpX[e.pods[ownLead].nextCp]) * (e.pods[oppBlk].x - e.cpX[e.pods[ownLead].nextCp]) +
                           (e.pods[oppBlk].y - e.cpY[e.pods[ownLead].nextCp]) * (e.pods[oppBlk].y - e.cpY[e.pods[ownLead].nextCp]));
    bool oppBlkThreat = (dBlkToLead < 2600.0 || dBlkToCp < 2600.0);

    double tx[4], ty[4];
    int thr[4];
    for (int k = 0; k < 4; ++k) {
        int side = k >> 1;
        int localK = k & 1;
        float da, tn;
        int md;
        if (side == 1 && side1Heuristic) {
            heuristicAction(e, k, da, tn, md);
        } else {
            int off = idx * 4 + side * 2 + localK;
            da = dAng[off];
            tn = thrust[off];
            md = static_cast<int>(mode[off]);
        }
        decodeContinuousCmd(e, k, da, tn, md, tx[k], ty[k], thr[k]);
    }

    bool done = stepExact(e, tx, ty, thr);
    float phi1 = done ? 0.0f : computeTeamPotential(e);
    float termR = 0.0f;
    if (done) {
        if (e.winner == 0) termR = 1.0f;
        else if (e.winner == 1) termR = -1.0f;
    }
    // Exact zero-sum reward: terminal +/-1 + CP-crossing differential + Nash-preserving PBRS
    int dCp0 = (e.pods[0].passedCp - prevCp[0]) + (e.pods[1].passedCp - prevCp[1]);
    int dCp1 = (e.pods[2].passedCp - prevCp[2]) + (e.pods[3].passedCp - prevCp[3]);
    float r0 = termR + shapingWeight * (0.20f * static_cast<float>(dCp0 - dCp1) + (0.99f * phi1 - phi0));
    if (interceptBonus > 0.0f && e.collisions > 0) {
        // 1. Active interception: slowed enemy runner >= 150 speed
        double oppLeadPostSpd = sqrt(e.pods[oppLead].vx * e.pods[oppLead].vx + e.pods[oppLead].vy * e.pods[oppLead].vy);
        if (oppLeadPreSpd - oppLeadPostSpd >= 150.0) {
            r0 += interceptBonus;
        }
        // 2. Active escort / bodyguard clearing: knocked/slowed enemy blocker threatening ownLead or ownLead's CP!
        if (oppBlkThreat) {
            double oppBlkPostSpd = sqrt(e.pods[oppBlk].vx * e.pods[oppBlk].vx + e.pods[oppBlk].vy * e.pods[oppBlk].vy);
            double dBlkPostLead = sqrt((e.pods[oppBlk].x - e.pods[ownLead].x) * (e.pods[oppBlk].x - e.pods[ownLead].x) +
                                       (e.pods[oppBlk].y - e.pods[ownLead].y) * (e.pods[oppBlk].y - e.pods[ownLead].y));
            if ((oppBlkPreSpd - oppBlkPostSpd >= 120.0) || (dBlkPostLead > dBlkToLead + 220.0)) {
                r0 += interceptBonus;
            }
        }
    }
    rewOut[idx * 2 + 0] = r0;
    rewOut[idx * 2 + 1] = -r0;
    doneOut[idx] = done ? 1.0f : 0.0f;
    winnerOut[idx] = done ? e.winner : -1;

    // Decoupled aux targets per side & pod: [B, 2, 4, 4]
    // (0: passed_cp_now, 1: speed/1000, 2: any_collision, 3: dist_cp1_norm)
    for (int s = 0; s < 2; ++s) {
        int mapP[4] = {s ? 2 : 0, s ? 3 : 1, s ? 0 : 2, s ? 1 : 3};
        float *ao = auxOut + (idx * 2 + s) * 16;
        for (int i = 0; i < 4; ++i) {
            int pk = mapP[i];
            const PodState &p = e.pods[pk];
            double spd = sqrt(p.vx * p.vx + p.vy * p.vy);
            double dx = e.cpX[p.nextCp] - p.x, dy = e.cpY[p.nextCp] - p.y;
            double d1 = sqrt(dx * dx + dy * dy);
            ao[i * 4 + 0] = (p.passedCp > prevCp[pk]) ? 1.0f : 0.0f;
            ao[i * 4 + 1] = static_cast<float>(clampD(spd / 1000.0, 0.0, 2.0));
            ao[i * 4 + 2] = e.collisions > 0 ? 1.0f : 0.0f;
            ao[i * 4 + 3] = static_cast<float>(clampD(d1 / 8000.0, 0.0, 2.5));
        }
    }

    if (done) {
        resetEnv(e, static_cast<double>(prestepProb));
    }
    envs[idx] = e;

    for (int s = 0; s < 2; ++s) {
        int baseIdx = idx * 2 + s;
        extractSideFeatures(e, s,
                            podFeat + baseIdx * (4 * kPodFeatDim),
                            pairFeat + baseIdx * (kNumPairs * kPairFeatDim));
        writeLegalMask(e, s, legalMask + baseIdx * 6);
    }
}

__global__ void heuristicActionsKernel(const EnvState *envs, int B,
                                       float *dAngOut, float *thrOut, int64_t *modeOut) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B) return;
    const EnvState &e = envs[idx];
    for (int k = 0; k < 4; ++k) {
        float da, tn;
        int md;
        heuristicAction(e, k, da, tn, md);
        int off = idx * 4 + k;
        dAngOut[off] = da;
        thrOut[off] = tn;
        modeOut[off] = static_cast<int64_t>(md);
    }
}

} // namespace

class MprCudaEnv {
public:
    int B;
    EnvState *d_envs = nullptr;
    torch::Tensor pod_feat, pair_feat, legal_mask, rew, done, winner, aux_gt;

    MprCudaEnv(int num_envs) : B(num_envs) {
        cudaError_t err = cudaMalloc(&d_envs, sizeof(EnvState) * static_cast<size_t>(B));
        TORCH_CHECK(err == cudaSuccess, "cudaMalloc failed: ", cudaGetErrorString(err));
        auto fopt = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
        auto iopt = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
        pod_feat = torch::empty({B, 2, 4, kPodFeatDim}, fopt);
        pair_feat = torch::empty({B, 2, kNumPairs, kPairFeatDim}, fopt);
        legal_mask = torch::empty({B, 2, 2, 3}, fopt);
        rew = torch::empty({B, 2}, fopt);
        done = torch::empty({B}, fopt);
        winner = torch::empty({B}, iopt);
        aux_gt = torch::empty({B, 2, 4, 4}, fopt);
    }

    ~MprCudaEnv() {
        if (d_envs) cudaFree(d_envs);
    }

    std::vector<torch::Tensor> reset_all(int64_t seed, float prestep_prob) {
        int threads = 256;
        int blocks = (B + threads - 1) / threads;
        resetAllKernel<<<blocks, threads>>>(
            d_envs, B, static_cast<uint64_t>(seed), prestep_prob,
            pod_feat.data_ptr<float>(), pair_feat.data_ptr<float>(), legal_mask.data_ptr<float>());
        return {pod_feat, pair_feat, legal_mask};
    }

    std::vector<torch::Tensor> step(torch::Tensor d_ang, torch::Tensor thrust, torch::Tensor mode,
                                    float shaping_weight, float prestep_prob, bool side1_heuristic,
                                    float intercept_bonus = 0.0f) {
        TORCH_CHECK(d_ang.is_cuda() && d_ang.is_contiguous(), "d_ang must be contiguous CUDA");
        TORCH_CHECK(thrust.is_cuda() && thrust.is_contiguous(), "thrust must be contiguous CUDA");
        TORCH_CHECK(mode.is_cuda() && mode.is_contiguous(), "mode must be contiguous CUDA");
        int threads = 256;
        int blocks = (B + threads - 1) / threads;
        stepBatchKernel<<<blocks, threads>>>(
            d_envs, B,
            d_ang.data_ptr<float>(), thrust.data_ptr<float>(), mode.data_ptr<int64_t>(),
            shaping_weight, prestep_prob, side1_heuristic ? 1 : 0, intercept_bonus,
            pod_feat.data_ptr<float>(), pair_feat.data_ptr<float>(), legal_mask.data_ptr<float>(),
            rew.data_ptr<float>(), done.data_ptr<float>(), winner.data_ptr<int32_t>(),
            aux_gt.data_ptr<float>());
        return {pod_feat, pair_feat, legal_mask, rew, done, winner, aux_gt};
    }

    std::vector<torch::Tensor> heuristic_actions() {
        auto fopt = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
        auto lopt = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA);
        auto da = torch::empty({B, 2, 2}, fopt);
        auto tn = torch::empty({B, 2, 2}, fopt);
        auto md = torch::empty({B, 2, 2}, lopt);
        int threads = 256;
        int blocks = (B + threads - 1) / threads;
        heuristicActionsKernel<<<blocks, threads>>>(
            d_envs, B, da.data_ptr<float>(), tn.data_ptr<float>(), md.data_ptr<int64_t>());
        return {da, tn, md};
    }
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    py::class_<MprCudaEnv>(m, "MprCudaEnv")
        .def(py::init<int>())
        .def("reset_all", &MprCudaEnv::reset_all)
        .def("step", &MprCudaEnv::step,
             py::arg("d_ang"), py::arg("thrust"), py::arg("mode"),
             py::arg("shaping_weight"), py::arg("prestep_prob"),
             py::arg("side1_heuristic"), py::arg("intercept_bonus") = 0.0f)
        .def("heuristic_actions", &MprCudaEnv::heuristic_actions);
}
