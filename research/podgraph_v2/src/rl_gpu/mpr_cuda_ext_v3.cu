// v3 Fused CUDA PyTorch Extension: Danger-Masked SHIELD + Persistent Plan Commitment + 2-Role Combat AI.
// Outputs per-turn raw pod kinematics `kin_out [B, 2, 2, 10]` so Python computes exact 4-turn Plan_GT for FREE!
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include "mpr_env_core_v3.cuh"

using namespace mpr_gpu;
using namespace mpr_gpu_v3;

namespace {

__global__ void resetAllV3Kernel(EnvStateV3 *envs, int B, uint64_t seed, float prestepProb,
                                 float *podFeat, float *pairFeat, float *legalMask) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B) return;
    EnvStateV3 ev{};
    ev.base.rng = (seed ^ (static_cast<uint64_t>(idx + 1) * 0x9E3779B97F4A7C15ULL)) | 1ULL;
    rngNext(ev.base.rng);
    resetEnvV3(ev, static_cast<double>(prestepProb));
    envs[idx] = ev;

    bool danger[4];
    computeDanger4(ev.base, danger);
    for (int s = 0; s < 2; ++s) {
        int baseIdx = idx * 2 + s;
        extractSideFeaturesV3(ev, s, 0.0f,
                              podFeat + baseIdx * (4 * kPodFeatDimV3),
                              pairFeat + baseIdx * (kNumPairs * kPairFeatDim));
        writeLegalMaskV3(ev.base, s, danger, legalMask + baseIdx * 6);
    }
}

__global__ void stepBatchV3Kernel(EnvStateV3 *envs, int B,
                                  const float *dAng, const float *thrust, const int64_t *mode,
                                  const float *planIn, // [B, 2, 2, 12] predicted plans to persist into next turn
                                  float shapingWeight, float prestepProb, int side1CombatFracB,
                                  float interceptBonus, float commitDropProb,
                                  float *podFeat, float *pairFeat, float *legalMask,
                                  float *rewOut, float *doneOut, int32_t *winnerOut,
                                  float *kinOut) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B) return;

    EnvStateV3 ev = envs[idx];
    EnvState &e = ev.base;

    bool dangerPre[4];
    computeDanger4(e, dangerPre);

    float phi0 = computeTeamPotential(e);
    int prevCp[4] = {e.pods[0].passedCp, e.pods[1].passedCp, e.pods[2].passedCp, e.pods[3].passedCp};

    // Track opponent lead & blocker pre-step speed for interception & escort signals
    int ownLead0 = comparePods(e, 1, 0) < 0 ? 1 : 0;
    int oppLead0 = comparePods(e, 3, 2) < 0 ? 3 : 2;
    int oppBlk0 = oppLead0 ^ 1;
    double oppLeadPreSpd = sqrt(e.pods[oppLead0].vx * e.pods[oppLead0].vx + e.pods[oppLead0].vy * e.pods[oppLead0].vy);
    double oppBlkPreSpd = sqrt(e.pods[oppBlk0].vx * e.pods[oppBlk0].vx + e.pods[oppBlk0].vy * e.pods[oppBlk0].vy);
    double dBlkToLead = sqrt((e.pods[oppBlk0].x - e.pods[ownLead0].x) * (e.pods[oppBlk0].x - e.pods[ownLead0].x) +
                             (e.pods[oppBlk0].y - e.pods[ownLead0].y) * (e.pods[oppBlk0].y - e.pods[ownLead0].y));
    double dBlkToCp = sqrt((e.pods[oppBlk0].x - e.cpX[e.pods[ownLead0].nextCp]) * (e.pods[oppBlk0].x - e.cpX[e.pods[ownLead0].nextCp]) +
                           (e.pods[oppBlk0].y - e.cpY[e.pods[ownLead0].nextCp]) * (e.pods[oppBlk0].y - e.cpY[e.pods[ownLead0].nextCp]));
    bool oppBlkThreat = (dBlkToLead < 2600.0 || dBlkToCp < 2600.0);

    // Also store pre-step kinematics for side 0 & side 1 own pods (for exact 4-turn Plan_GT!)
    double preFwdX[4], preFwdY[4];
    for (int k = 0; k < 4; ++k) {
        const PodState &p = e.pods[k];
        if (p.angleDeg < 0.0) {
            double dx = e.cpX[p.nextCp] - p.x, dy = e.cpY[p.nextCp] - p.y;
            double d = sqrt(dx * dx + dy * dy);
            preFwdX[k] = d > 1.0 ? dx / d : 1.0;
            preFwdY[k] = d > 1.0 ? dy / d : 0.0;
        } else {
            preFwdX[k] = cos(p.angleRad);
            preFwdY[k] = sin(p.angleRad);
        }
    }

    bool useCombatS1 = (idx >= B - side1CombatFracB);
    double tx[4], ty[4];
    int thr[4];
    for (int k = 0; k < 4; ++k) {
        int side = k >> 1;
        int localK = k & 1;
        float da, tn;
        int md;
        if (side == 1 && useCombatS1) {
            combatHeuristicAction(e, k, dangerPre, da, tn, md);
        } else {
            int off = idx * 4 + side * 2 + localK;
            da = dAng[off];
            tn = thrust[off];
            md = static_cast<int>(mode[off]);
            if (md == 2 && !dangerPre[k]) md = 0; // enforce exact danger mask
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

    int dCp0 = (e.pods[0].passedCp - prevCp[0]) + (e.pods[1].passedCp - prevCp[1]);
    int dCp1 = (e.pods[2].passedCp - prevCp[2]) + (e.pods[3].passedCp - prevCp[3]);
    float r0 = termR + shapingWeight * (0.20f * static_cast<float>(dCp0 - dCp1) + (0.99f * phi1 - phi0));

    bool hitOppLead = false, clearedOppBlk = false;
    if (e.collisions > 0) {
        double oppLeadPostSpd = sqrt(e.pods[oppLead0].vx * e.pods[oppLead0].vx + e.pods[oppLead0].vy * e.pods[oppLead0].vy);
        if (oppLeadPreSpd - oppLeadPostSpd >= 150.0) hitOppLead = true;
        if (oppBlkThreat) {
            double oppBlkPostSpd = sqrt(e.pods[oppBlk0].vx * e.pods[oppBlk0].vx + e.pods[oppBlk0].vy * e.pods[oppBlk0].vy);
            double dBlkPostLead = sqrt((e.pods[oppBlk0].x - e.pods[ownLead0].x) * (e.pods[oppBlk0].x - e.pods[ownLead0].x) +
                                       (e.pods[oppBlk0].y - e.pods[ownLead0].y) * (e.pods[oppBlk0].y - e.pods[ownLead0].y));
            if ((oppBlkPreSpd - oppBlkPostSpd >= 120.0) || (dBlkPostLead > dBlkToLead + 220.0)) clearedOppBlk = true;
        }
    }
    if (interceptBonus > 0.0f) {
        if (hitOppLead) r0 += interceptBonus;
        if (clearedOppBlk) r0 += interceptBonus;
    }
    rewOut[idx * 2 + 0] = r0;
    rewOut[idx * 2 + 1] = -r0;
    doneOut[idx] = done ? 1.0f : 0.0f;
    winnerOut[idx] = done ? e.winner : -1;

    // Emit post-step kinematics for exact 4-turn Plan_GT reconstruction in Python:
    // [x, y, vx, vy, fwdX, fwdY, passedCp_now, hit_flag, escort_flag, is_lead]
    for (int s = 0; s < 2; ++s) {
        int leadK = comparePods(e, s * 2 + 1, s * 2) < 0 ? 1 : 0;
        for (int lk = 0; lk < 2; ++lk) {
            int pk = s * 2 + lk;
            const PodState &p = e.pods[pk];
            float *ko = kinOut + ((idx * 2 + s) * 2 + lk) * kKinDim;
            ko[0] = static_cast<float>(p.x);
            ko[1] = static_cast<float>(p.y);
            ko[2] = static_cast<float>(p.vx);
            ko[3] = static_cast<float>(p.vy);
            ko[4] = static_cast<float>(preFwdX[pk]);
            ko[5] = static_cast<float>(preFwdY[pk]);
            ko[6] = (p.passedCp > prevCp[pk]) ? 1.0f : 0.0f;
            ko[7] = (s == 0 && hitOppLead) ? 1.0f : (e.collisions > 0 ? 0.5f : 0.0f);
            ko[8] = (s == 0 && clearedOppBlk) ? 1.0f : 0.0f;
            ko[9] = (lk == leadK) ? 1.0f : 0.0f;
        }
    }

    if (done) {
        resetEnvV3(ev, static_cast<double>(prestepProb));
    } else {
        // Persist predicted plans into EnvStateV3 with smooth EMA (0.65 new + 0.35 prev) for cross-turn stability!
        for (int s = 0; s < 2; ++s) {
            ev.planStreak[s] = fminf(1.0f, ev.planStreak[s] + 0.1f);
            for (int lk = 0; lk < 2; ++lk) {
                const float *pin = planIn + ((idx * 2 + s) * 2 + lk) * kPlanDim;
                for (int d = 0; d < kPlanDim - 1; ++d) {
                    ev.prevPlan[s][lk][d] = 0.65f * pin[d] + 0.35f * ev.prevPlan[s][lk][d];
                }
                ev.prevPlan[s][lk][kPlanDim - 1] = ev.planStreak[s];
            }
        }
    }
    envs[idx] = ev;

    bool dangerPost[4];
    computeDanger4(ev.base, dangerPost);
    for (int s = 0; s < 2; ++s) {
        float keepCommit = (commitDropProb <= 0.0f || rngUniform(ev.base.rng) >= static_cast<double>(commitDropProb)) ? 1.0f : 0.0f;
        int baseIdx = idx * 2 + s;
        extractSideFeaturesV3(ev, s, keepCommit,
                              podFeat + baseIdx * (4 * kPodFeatDimV3),
                              pairFeat + baseIdx * (kNumPairs * kPairFeatDim));
        writeLegalMaskV3(ev.base, s, dangerPost, legalMask + baseIdx * 6);
    }
    envs[idx].base.rng = ev.base.rng;
}

__global__ void combatHeuristicActionsKernel(const EnvStateV3 *envs, int B,
                                             float *dAngOut, float *thrOut, int64_t *modeOut) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B) return;
    const EnvState &e = envs[idx].base;
    bool danger[4];
    computeDanger4(e, danger);
    for (int k = 0; k < 4; ++k) {
        float da, tn;
        int md;
        combatHeuristicAction(e, k, danger, da, tn, md);
        int off = idx * 4 + k;
        dAngOut[off] = da;
        thrOut[off] = tn;
        modeOut[off] = static_cast<int64_t>(md);
    }
}

} // namespace

class MprCudaEnvV3 {
public:
    int B;
    EnvStateV3 *d_envs = nullptr;
    torch::Tensor pod_feat, pair_feat, legal_mask, rew, done, winner, kin_out;

    MprCudaEnvV3(int num_envs) : B(num_envs) {
        cudaError_t err = cudaMalloc(&d_envs, sizeof(EnvStateV3) * static_cast<size_t>(B));
        TORCH_CHECK(err == cudaSuccess, "cudaMalloc failed: ", cudaGetErrorString(err));
        auto fopt = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
        auto iopt = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
        pod_feat = torch::empty({B, 2, 4, kPodFeatDimV3}, fopt);
        pair_feat = torch::empty({B, 2, kNumPairs, kPairFeatDim}, fopt);
        legal_mask = torch::empty({B, 2, 2, 3}, fopt);
        rew = torch::empty({B, 2}, fopt);
        done = torch::empty({B}, fopt);
        winner = torch::empty({B}, iopt);
        kin_out = torch::empty({B, 2, 2, kKinDim}, fopt);
    }

    ~MprCudaEnvV3() {
        if (d_envs) cudaFree(d_envs);
    }

    std::vector<torch::Tensor> reset_all(int64_t seed, float prestep_prob) {
        int threads = 256;
        int blocks = (B + threads - 1) / threads;
        resetAllV3Kernel<<<blocks, threads>>>(
            d_envs, B, static_cast<uint64_t>(seed), prestep_prob,
            pod_feat.data_ptr<float>(), pair_feat.data_ptr<float>(), legal_mask.data_ptr<float>());
        return {pod_feat, pair_feat, legal_mask};
    }

    std::vector<torch::Tensor> step(torch::Tensor d_ang, torch::Tensor thrust, torch::Tensor mode,
                                    torch::Tensor plan_in,
                                    float shaping_weight, float prestep_prob, int side1_combat_count,
                                    float intercept_bonus, float commit_drop_prob) {
        TORCH_CHECK(d_ang.is_cuda() && d_ang.is_contiguous(), "d_ang CUDA contiguous required");
        TORCH_CHECK(thrust.is_cuda() && thrust.is_contiguous(), "thrust CUDA contiguous required");
        TORCH_CHECK(mode.is_cuda() && mode.is_contiguous(), "mode CUDA contiguous required");
        TORCH_CHECK(plan_in.is_cuda() && plan_in.is_contiguous(), "plan_in CUDA contiguous required");
        int threads = 256;
        int blocks = (B + threads - 1) / threads;
        stepBatchV3Kernel<<<blocks, threads>>>(
            d_envs, B,
            d_ang.data_ptr<float>(), thrust.data_ptr<float>(), mode.data_ptr<int64_t>(),
            plan_in.data_ptr<float>(),
            shaping_weight, prestep_prob, side1_combat_count, intercept_bonus, commit_drop_prob,
            pod_feat.data_ptr<float>(), pair_feat.data_ptr<float>(), legal_mask.data_ptr<float>(),
            rew.data_ptr<float>(), done.data_ptr<float>(), winner.data_ptr<int32_t>(),
            kin_out.data_ptr<float>());
        return {pod_feat, pair_feat, legal_mask, rew, done, winner, kin_out};
    }

    std::vector<torch::Tensor> combat_heuristic_actions() {
        auto fopt = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
        auto lopt = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA);
        auto da = torch::empty({B, 2, 2}, fopt);
        auto tn = torch::empty({B, 2, 2}, fopt);
        auto md = torch::empty({B, 2, 2}, lopt);
        int threads = 256;
        int blocks = (B + threads - 1) / threads;
        combatHeuristicActionsKernel<<<blocks, threads>>>(
            d_envs, B, da.data_ptr<float>(), tn.data_ptr<float>(), md.data_ptr<int64_t>());
        return {da, tn, md};
    }
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    py::class_<MprCudaEnvV3>(m, "MprCudaEnvV3")
        .def(py::init<int>())
        .def("reset_all", &MprCudaEnvV3::reset_all)
        .def("step", &MprCudaEnvV3::step)
        .def("combat_heuristic_actions", &MprCudaEnvV3::combat_heuristic_actions);
}
