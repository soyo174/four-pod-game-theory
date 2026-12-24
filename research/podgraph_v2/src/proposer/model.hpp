#pragma once
// L3 Model Abstraction: Decouples search & tactical menus from neural backends.
// Supports GeometricModel (zero-NN), V118Backend (regression baseline), and PodGraphV2Backend.
#include "../core/belief.hpp"
#include "../geometry/solo_reach.hpp"

namespace mpr {

constexpr int V2_PLAN_DIM = 16;
constexpr int V2_QUERY_DIM = 32;
constexpr int V2_ACT_FEAT_DIM = 16;

struct ActionFeat {
    float v[V2_ACT_FEAT_DIM] = {};
};

struct ModelEval {
    float value[2] = {0.0f, 0.0f};                 // value[0] = -value[1] (team 0 / team 1)
    float discreteLogits[2][50] = {};              // Track A: role logit + 49 joint logits
    float podPlan[4][V2_PLAN_DIM] = {};            // Explicit 16-dim future plan per pod
    float podQuery[4][V2_QUERY_DIM] = {};          // Track B: per-pod action query vector
    bool hasDiscrete = false;
    bool hasPlan = false;
    bool hasScorer = false;
};

struct IModel {
    virtual ~IModel() = default;

    // Fast leaf evaluation from team 0 perspective in [-1, 1] (skips policy & plan heads).
    virtual float evalValue(const Track &tr, const GameState &g, const TeamCommitment &commit,
                            const SoloReach &solo) const = 0;

    // Full evaluation producing symmetric values, optional discrete logits, explicit plans & scorer queries.
    virtual void evalFull(const Track &tr, const GameState &g, const TeamCommitment &commit,
                          const SoloReach &solo, ModelEval &out) const = 0;

    // Fast single-side discrete policy logits (avoids running both perspectives inside Scout).
    virtual bool evalSidePolicy(const Track &tr, const GameState &g, int side,
                                const TeamCommitment &commit, const SoloReach &solo,
                                float outLogits50[50]) const {
        ModelEval ev{};
        evalFull(tr, g, commit, solo, ev);
        if (!ev.hasDiscrete) return false;
        std::memcpy(outLogits50, ev.discreteLogits[side], sizeof(float) * 50);
        return true;
    }

    // Dual-branch role-equivariant policy (PodGraph-v2):
    //   outLogits01[50] assumes pod (2*side) is lead and (2*side+1) is support.
    //   outLogits10[50] assumes pod (2*side+1) is lead and (2*side) is support.
    //   logits[0] is the branch role logit; logits[1..49] are the 7x7 joint logits.
    virtual bool evalSidePolicyDual(const Track &tr, const GameState &g, int side,
                                    const TeamCommitment &commit, const SoloReach &solo,
                                    float outLogits01[50], float outLogits10[50]) const {
        (void)tr; (void)g; (void)side; (void)commit; (void)solo;
        (void)outLogits01; (void)outLogits10;
        return false;
    }

    // Score an arbitrary (non-49) candidate joint move using Track B Action Scorer.
    virtual float scoreCandidate(const ModelEval &ev, int side, const ActionFeat &a0,
                                 const ActionFeat &a1) const {
        (void)ev;
        (void)side;
        (void)a0;
        (void)a1;
        return 0.0f;
    }
};

// Pure geometric baseline model (zero weights, instant evaluation, exact anti-symmetry).
struct GeometricModel final : public IModel {
    float evalValue(const Track &tr, const GameState &g, const TeamCommitment &commit,
                    const SoloReach &solo) const override {
        (void)commit;
        if (g.terminal) return g.winner == RESULT_DRAW ? 0.0f : (g.winner == 0 ? 1.0f : -1.0f);
        double best[2] = {1e9, 1e9};
        for (int i = 0; i < 4; ++i) {
            best[i / 2] = std::min(best[i / 2], solo.totalRemainingTurns(tr, g.pods[i]));
        }
        float u = std::tanh(static_cast<float>((best[1] - best[0]) * 0.14));
        applyTimeoutShaping(tr, g, u);
        return static_cast<float>(clampD(u, -1.0, 1.0));
    }

    void evalFull(const Track &tr, const GameState &g, const TeamCommitment &commit,
                  const SoloReach &solo, ModelEval &out) const override {
        out = {};
        float v0 = evalValue(tr, g, commit, solo);
        out.value[0] = v0;
        out.value[1] = -v0;
    }
};

} // namespace mpr
