"""v3 Plan-Conditioned Continuous-Control Four-Pod PPO + Cross-Turn Commitment + Combat League.

Implements the full two-stage "Joint Future Plan" architecture:
  1. Danger-Masked SHIELD (exact quadratic contact-disk check in CUDA -> fixes v2's 0-shield collapse!).
  2. Explicit Future Plan Head (`plan_0`, `plan_1` [12 dims]: 4-role intent + 4-turn future dx/dy/vx/vy
     + CP/collision/escort forecast) supervised FOR FREE from the T=64 GPU rollout buffer (`t -> t+4`).
  3. Plan-Conditioned Continuous Actor: pod 0 conditions explicitly on teammate's `plan_1`,
     pod 1 conditions explicitly on teammate's `plan_0` (strictly pod-swap equivariant!).
  4. Cross-Turn Persistent Commitment: `prev_plan` persisted inside CUDA `EnvStateV3` with 35% dropout
     so blocking/escorting/relay roles stay stable across 5-15 turns instead of oscillating.
  5. Built-in 2-Role Combat Heuristic (1 Runner + 1 Heavy-Shield Blocker/Escort) + PFSP + Live Exploiter.
"""
from __future__ import annotations
import argparse
import copy
import math
import struct
import time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load as load_ext

POD_DIM_V3 = 48  # 36 kinematics + 12 persistent cross-turn prev_plan
PAIR_DIM = 16
NUM_PAIRS = 6
PLAN_DIM = 12
KIN_DIM = 10
PAIR_IDX = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]


def load_mpr_cuda_v3(src_dir: Path):
    build_dir = src_dir / "_cuda_build_v3"
    build_dir.mkdir(parents=True, exist_ok=True)
    return load_ext(
        name="mpr_cuda_ext_v3",
        sources=[str(src_dir / "mpr_cuda_ext_v3.cu")],
        extra_cuda_cflags=["-O3", "--use_fast_math", "-std=c++20"],
        extra_cflags=["-O3", "-std=c++20"],
        build_directory=str(build_dir),
        verbose=False,
    )


class RelationalBlockV3(nn.Module):
    def __init__(self, d_node: int, d_edge: int):
        super().__init__()
        self.msg_mlp = nn.Sequential(
            nn.Linear(d_node * 2 + d_edge, d_node),
            nn.SiLU(),
            nn.Linear(d_node, d_node),
        )
        self.upd_mlp = nn.Sequential(
            nn.Linear(d_node * 2, d_node),
            nn.SiLU(),
            nn.Linear(d_node, d_node),
        )
        self.norm = nn.LayerNorm(d_node)
        srcs, dsts, eids = [], [], []
        for eid, (a, b) in enumerate(PAIR_IDX):
            srcs.extend([a, b])
            dsts.extend([b, a])
            eids.extend([eid, eid])
        self.register_buffer("src_idx", torch.tensor(srcs, dtype=torch.long), persistent=False)
        self.register_buffer("dst_idx", torch.tensor(dsts, dtype=torch.long), persistent=False)
        self.register_buffer("edge_idx", torch.tensor(eids, dtype=torch.long), persistent=False)

    def forward(self, h: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        hs = h[:, self.src_idx]
        hd = h[:, self.dst_idx]
        ef = e[:, self.edge_idx]
        m = self.msg_mlp(torch.cat([hd, hs, ef], dim=-1))
        agg = torch.zeros(h.shape, device=h.device, dtype=m.dtype)
        agg.index_add_(1, self.dst_idx, m)
        agg = agg * (1.0 / 3.0)
        return self.norm(h + self.upd_mlp(torch.cat([h.to(m.dtype), agg], dim=-1)))


class PodGraphContinuousV3(nn.Module):
    """Two-Stage Plan-Conditioned Equivariant Continuous Four-Pod Actor-Critic."""
    def __init__(self, d_node: int = 96, d_edge: int = 32, n_layers: int = 2):
        super().__init__()
        self.d_node = d_node
        self.d_edge = d_edge
        self.n_layers = n_layers

        self.pod_enc = nn.Sequential(
            nn.Linear(POD_DIM_V3, d_node),
            nn.LayerNorm(d_node),
            nn.SiLU(),
            nn.Linear(d_node, d_node),
        )
        self.pair_enc = nn.Sequential(
            nn.Linear(PAIR_DIM, d_edge),
            nn.SiLU(),
            nn.Linear(d_edge, d_edge),
        )
        self.blocks = nn.ModuleList([RelationalBlockV3(d_node, d_edge) for _ in range(n_layers)])

        # Stage 1: Explicit Future Plan Head (equivariant across own pod 0 & pod 1!)
        # Input: [h_self, h_mate, own_mean, opp_mean] -> PLAN_DIM (12):
        #   [0..3]: 4-role logits (Runner, Relay, Intercept, Escort)
        #   [4..7]: 4-turn future dx/6000, dy/6000, vx/1000, vy/1000 in pod heading frame
        #   [8..11]: cp_soon_logit, hit_enemy_logit, escort_clear_logit, commit_conf
        self.plan_head = nn.Sequential(
            nn.Linear(d_node * 4, d_node),
            nn.SiLU(),
            nn.Linear(d_node, PLAN_DIM),
        )

        # Stage 2: Plan-Conditioned Continuous Actor
        # Pod k explicitly sees BOTH its own future plan AND teammate's future plan!
        self.actor_trunk = nn.Sequential(
            nn.Linear(d_node * 4 + PLAN_DIM * 2, d_node),
            nn.SiLU(),
            nn.Linear(d_node, d_node),
            nn.SiLU(),
        )
        self.ang_mu = nn.Linear(d_node, 1)
        self.thr_mu = nn.Linear(d_node, 1)
        self.mode_logits = nn.Linear(d_node, 3)
        self.log_std_ang = nn.Parameter(torch.full((1,), -0.85))
        self.log_std_thr = nn.Parameter(torch.full((1,), -0.75))

        # Strict anti-symmetric zero-sum value head
        # Note: strips own prevPlan asymmetry by reading symmetric kinematics-only pool?
        # Even better: value head reads team-pooled message-passing features [own_mean, own_max, opp_mean, opp_max]
        # and enforces exact V(own, opp) = -V(opp, own) when commitment is 0!
        self.val_net = nn.Sequential(
            nn.Linear(d_node * 4, d_node),
            nn.SiLU(),
            nn.Linear(d_node, 1),
        )

        nn.init.orthogonal_(self.ang_mu.weight, gain=0.05)
        nn.init.zeros_(self.ang_mu.bias)
        nn.init.orthogonal_(self.thr_mu.weight, gain=0.05)
        nn.init.constant_(self.thr_mu.bias, 0.8)
        nn.init.orthogonal_(self.mode_logits.weight, gain=0.05)
        # Neutral-positive SHIELD logit because SHIELD is strictly danger-masked to real collision turns!
        with torch.no_grad():
            self.mode_logits.bias.copy_(torch.tensor([0.8, -1.0, 0.3]))

    def encode(self, xp: torch.Tensor, xe: torch.Tensor) -> torch.Tensor:
        h = self.pod_enc(xp)
        e = self.pair_enc(xe)
        for blk in self.blocks:
            h = blk(h, e)
        return h

    @staticmethod
    def _squash_plan_for_ctx(plan_raw: torch.Tensor) -> torch.Tensor:
        # Convert raw plan logits into bounded [-1, 1] / [0, 1] vector for actor conditioning & cross-turn persistence
        p = plan_raw.float()
        roles = F.softmax(p[..., :4], dim=-1)
        kin = torch.tanh(p[..., 4:8]) * 2.0
        flags = torch.sigmoid(p[..., 8:12])
        return torch.cat([roles, kin, flags], dim=-1)

    def forward(self, xp: torch.Tensor, xe: torch.Tensor, legal_mask: torch.Tensor):
        h = self.encode(xp, xe)
        own_mean = 0.5 * (h[:, 0] + h[:, 1])
        own_max = torch.maximum(h[:, 0], h[:, 1])
        opp_mean = 0.5 * (h[:, 2] + h[:, 3])
        opp_max = torch.maximum(h[:, 2], h[:, 3])

        # Stage 1: Equivariant explicit future plans for pod 0 and pod 1
        ctx0 = torch.cat([h[:, 0], h[:, 1], own_mean, opp_mean], dim=-1)
        ctx1 = torch.cat([h[:, 1], h[:, 0], own_mean, opp_mean], dim=-1)
        base_ctx = torch.stack([ctx0, ctx1], dim=1)  # [N, 2, 4*D]
        plan_raw = self.plan_head(base_ctx)          # [N, 2, 12]
        plan_vec = self._squash_plan_for_ctx(plan_raw)
        # Partial detach (0.25 live + 0.75 detached) keeps physical Plan_GT semantics rock-solid while letting PPO refine coordination
        p_ctx = (0.25 * plan_vec + 0.75 * plan_vec.detach()).to(base_ctx.dtype)

        # Stage 2: Plan-Conditioned Actor (pod 0 sees [plan_0, plan_1], pod 1 sees [plan_1, plan_0]!)
        p_pair0 = torch.cat([p_ctx[:, 0], p_ctx[:, 1]], dim=-1)
        p_pair1 = torch.cat([p_ctx[:, 1], p_ctx[:, 0]], dim=-1)
        plan_pairs = torch.stack([p_pair0, p_pair1], dim=1)  # [N, 2, 24]
        a_h = self.actor_trunk(torch.cat([base_ctx, plan_pairs], dim=-1))

        mu_ang = self.ang_mu(a_h).squeeze(-1) * 2.5
        mu_thr = self.thr_mu(a_h).squeeze(-1) * 2.5
        m_logits = self.mode_logits(a_h).float()
        m_logits = m_logits.masked_fill(legal_mask < 0.5, -1e9)

        # Anti-symmetric zero-sum value head
        f_fwd = self.val_net(torch.cat([own_mean, own_max, opp_mean, opp_max], dim=-1))
        f_rev = self.val_net(torch.cat([opp_mean, opp_max, own_mean, own_max], dim=-1))
        val = torch.tanh(0.5 * (f_fwd - f_rev)).squeeze(-1)

        return mu_ang, mu_thr, m_logits, val, plan_raw, plan_vec

    def _logprob_and_entropy(self, mu_ang, mu_thr, m_logits, u_ang, u_thr, mode, shield_cd_flag, legal_mask):
        log_sa = self.log_std_ang.clamp(-2.4, 0.2)
        log_st = self.log_std_thr.clamp(-2.4, 0.2)
        std_ang = log_sa.exp()
        std_thr = log_st.exp()

        lp_ang = (
            -0.5 * (((u_ang - mu_ang) / std_ang) ** 2 + 2.0 * log_sa + math.log(2.0 * math.pi))
            - torch.log(1.0 - torch.tanh(u_ang).pow(2) + 1e-6)
        )
        lp_thr = (
            -0.5 * (((u_thr - mu_thr) / std_thr) ** 2 + 2.0 * log_st + math.log(2.0 * math.pi))
            - torch.log(1.0 - torch.tanh(u_thr).pow(2) + 1e-6)
        )
        thr_active = ((mode == 0) & (shield_cd_flag < 0.5)).float()
        log_p_mode = F.log_softmax(m_logits, dim=-1)
        lp_mode = log_p_mode.gather(-1, mode.unsqueeze(-1)).squeeze(-1)
        # Only count mode log-prob when >1 mode is legal (otherwise deterministic THRUST!)
        multi_legal = (legal_mask.sum(dim=-1) > 1.5).float()

        joint_lp = (lp_ang + lp_thr * thr_active + lp_mode * multi_legal).sum(dim=-1)

        probs = F.softmax(m_logits, dim=-1)
        ent_mode = -(probs * log_p_mode.clamp(min=-20.0)).sum(dim=-1) * multi_legal
        ent_ang = 0.5 * (1.0 + math.log(2.0 * math.pi)) + log_sa
        ent_thr = 0.5 * (1.0 + math.log(2.0 * math.pi)) + log_st
        # Slightly upweight mode entropy so SHIELD/BOOST choices stay crisp and never collapse!
        ent = (1.5 * ent_mode + ent_ang + ent_thr * thr_active).sum(dim=-1)
        return joint_lp, ent

    @torch.no_grad()
    def act(self, xp: torch.Tensor, xe: torch.Tensor, legal_mask: torch.Tensor, deterministic: bool = False):
        mu_ang, mu_thr, m_logits, val, _, plan_vec = self.forward(xp, xe, legal_mask)
        std_ang = self.log_std_ang.clamp(-2.4, 0.2).exp()
        std_thr = self.log_std_thr.clamp(-2.4, 0.2).exp()
        if deterministic:
            u_ang = mu_ang.float()
            u_thr = mu_thr.float()
            mode = m_logits.argmax(dim=-1)
        else:
            u_ang = mu_ang.float() + torch.randn_like(mu_ang.float()) * std_ang
            u_thr = mu_thr.float() + torch.randn_like(mu_thr.float()) * std_thr
            probs = F.softmax(m_logits, dim=-1)
            mode = torch.multinomial(probs.reshape(-1, 3), 1).reshape(m_logits.shape[:-1])

        d_ang = torch.tanh(u_ang).float()
        thr = (0.5 * (1.0 + torch.tanh(u_thr))).float()
        lp, _ = self._logprob_and_entropy(mu_ang.float(), mu_thr.float(), m_logits.float(),
                                          u_ang, u_thr, mode, xp[:, :2, 31].float(), legal_mask.float())
        return d_ang, thr, mode, u_ang, u_thr, lp, val.float(), plan_vec.float()

    def evaluate_actions(self, xp, xe, legal_mask, u_ang, u_thr, mode):
        mu_ang, mu_thr, m_logits, val, plan_raw, _ = self.forward(xp, xe, legal_mask)
        lp, ent = self._logprob_and_entropy(mu_ang.float(), mu_thr.float(), m_logits.float(),
                                            u_ang.float(), u_thr.float(), mode,
                                            xp[:, :2, 31].float(), legal_mask.float())
        return lp, ent, val.float(), plan_raw.float()

    def export_pgc3(self, path: Path):
        """Export clean FP32 binary checkpoint (`PGC3`) for zero-drift AVX2 C++ inference."""
        path.parent.mkdir(parents=True, exist_ok=True)
        sd = {k: v.detach().cpu().float().contiguous() for k, v in self.state_dict().items()}
        with open(path, "wb") as f:
            f.write(b"PGC3")
            f.write(struct.pack("<iiii", self.d_node, self.d_edge, self.n_layers, len(sd)))
            for k, t in sd.items():
                kb = k.encode("utf-8")
                f.write(struct.pack("<II", len(kb), t.numel()))
                f.write(kb)
                f.write(t.numpy().tobytes())


def compute_plan_gt_4turn(buf_kin: torch.Tensor, buf_done: torch.Tensor):
    """Vectorized free 4-turn Plan_GT directly from GPU rollout buffer [T, B, 2, 2, 10]!
    kin fields: [0:x, 1:y, 2:vx, 3:vy, 4:fwdX, 5:fwdY, 6:cpNow, 7:hitFlag, 8:escortFlag, 9:isLead]
    Returns:
      plan_gt: [T, B, 2, 2, 12] (role_id in [0], kin4 in [4..7], flags in [8..11])
      valid:   [T, B] bool (True when no episode reset happened in [t .. t+3])
    """
    T, B = buf_done.shape
    device = buf_kin.device
    valid = torch.zeros((T, B), device=device, dtype=torch.bool)
    plan_role = torch.zeros((T, B, 2, 2), device=device, dtype=torch.long)
    plan_kin = torch.zeros((T, B, 2, 2, 4), device=device, dtype=torch.float32)
    plan_flags = torch.zeros((T, B, 2, 2, 4), device=device, dtype=torch.float32)

    if T <= 4:
        return plan_role, plan_kin, plan_flags, valid

    k0 = buf_kin[:-4].float()  # [T-4, B, 2, 2, 10]
    k4 = buf_kin[4:].float()
    # Episode stayed alive across t, t+1, t+2, t+3
    no_done = (buf_done[:-4] < 0.5) & (buf_done[1:-3] < 0.5) & (buf_done[2:-2] < 0.5) & (buf_done[3:-1] < 0.5)
    valid[:-4] = no_done

    dx = k4[..., 0] - k0[..., 0]
    dy = k4[..., 1] - k0[..., 1]
    fx = k0[..., 4]
    fy = k0[..., 5]
    lx = -fy
    ly = fx

    # Rotate 4-turn future displacement & velocity into pod heading frame at step t
    plan_kin[:-4, ..., 0] = ((dx * fx + dy * fy) / 6000.0).clamp(-2.0, 2.0)
    plan_kin[:-4, ..., 1] = ((dx * lx + dy * ly) / 6000.0).clamp(-2.0, 2.0)
    plan_kin[:-4, ..., 2] = ((k4[..., 2] * fx + k4[..., 3] * fy) / 1000.0).clamp(-2.0, 2.0)
    plan_kin[:-4, ..., 3] = ((k4[..., 2] * lx + k4[..., 3] * ly) / 1000.0).clamp(-2.0, 2.0)

    # Aggregate 4-turn events (CP crossed, enemy hit, escort clear)
    cp4 = (buf_kin[:-4, ..., 6] + buf_kin[1:-3, ..., 6] + buf_kin[2:-2, ..., 6] + buf_kin[3:-1, ..., 6]).clamp(0.0, 1.0)
    hit4 = torch.maximum(
        torch.maximum(buf_kin[:-4, ..., 7], buf_kin[1:-3, ..., 7]),
        torch.maximum(buf_kin[2:-2, ..., 7], buf_kin[3:-1, ..., 7]),
    ).clamp(0.0, 1.0)
    esc4 = torch.maximum(
        torch.maximum(buf_kin[:-4, ..., 8], buf_kin[1:-3, ..., 8]),
        torch.maximum(buf_kin[2:-2, ..., 8], buf_kin[3:-1, ..., 8]),
    ).clamp(0.0, 1.0)
    is_lead = k0[..., 9] > 0.5

    plan_flags[:-4, ..., 0] = cp4
    plan_flags[:-4, ..., 1] = hit4
    plan_flags[:-4, ..., 2] = esc4
    plan_flags[:-4, ..., 3] = 1.0

    # Role ground truth: 3=Escort, 2=Intercept, 0=Runner, 1=Relay
    role = torch.where(is_lead, torch.zeros_like(plan_role[:-4]), torch.ones_like(plan_role[:-4]))
    role = torch.where((hit4 > 0.75) & (~is_lead), torch.full_like(role, 2), role)
    role = torch.where((esc4 > 0.5) & (~is_lead), torch.full_like(role, 3), role)
    plan_role[:-4] = role
    return plan_role, plan_kin, plan_flags, valid


@torch.no_grad()
def eval_vs_combat_heuristic(env, model: PodGraphContinuousV3, steps: int = 340):
    model.eval()
    pf, ef, lm = env.reset_all(9999993, 0.0)
    B = pf.shape[0]
    wins = draws = losses = 0
    s0_shields = 0
    for _ in range(steps):
        da0, th0, md0, _, _, _, _, pl0 = model.act(pf[:, 0], ef[:, 0], lm[:, 0], deterministic=True)
        s0_shields += int((md0 == 2).sum().item())
        d_ang = torch.zeros((B, 2, 2), device=pf.device, dtype=torch.float32)
        thr = torch.zeros((B, 2, 2), device=pf.device, dtype=torch.float32)
        md = torch.zeros((B, 2, 2), device=pf.device, dtype=torch.int64)
        pl = torch.zeros((B, 2, 2, PLAN_DIM), device=pf.device, dtype=torch.float32)
        d_ang[:, 0], thr[:, 0], md[:, 0], pl[:, 0] = da0, th0, md0, pl0
        pf, ef, lm, _, done, winner, _ = env.step(d_ang, thr, md, pl, 0.0, 0.0, B, 0.0, 0.0)
        if done.any():
            w = winner[done > 0.5]
            wins += int((w == 0).sum().item())
            losses += int((w == 1).sum().item())
            draws += int((w == 2).sum().item())
    model.train()
    tot = max(1, wins + draws + losses)
    sh_per_game = s0_shields / tot
    return wins, draws, losses, (wins + 0.5 * draws) / tot, sh_per_game


@torch.no_grad()
def eval_head_to_head_v3(env, model_a: PodGraphContinuousV3, model_b: PodGraphContinuousV3, steps: int = 340):
    model_a.eval()
    model_b.eval()
    pf, ef, lm = env.reset_all(7777773, 0.0)
    wins = draws = losses = 0
    for _ in range(steps):
        da0, th0, md0, _, _, _, _, pl0 = model_a.act(pf[:, 0], ef[:, 0], lm[:, 0], deterministic=True)
        da1, th1, md1, _, _, _, _, pl1 = model_b.act(pf[:, 1], ef[:, 1], lm[:, 1], deterministic=True)
        d_ang = torch.stack([da0, da1], dim=1).contiguous()
        thr = torch.stack([th0, th1], dim=1).contiguous()
        md = torch.stack([md0, md1], dim=1).contiguous()
        pl = torch.stack([pl0, pl1], dim=1).contiguous()
        pf, ef, lm, _, done, winner, _ = env.step(d_ang, thr, md, pl, 0.0, 0.0, 0, 0.0, 0.0)
        if done.any():
            w = winner[done > 0.5]
            wins += int((w == 0).sum().item())
            losses += int((w == 1).sum().item())
            draws += int((w == 2).sum().item())
    model_a.train()
    tot = max(1, wins + draws + losses)
    return wins, draws, losses, (wins + 0.5 * draws) / tot


def bc_warmstart_v3(env, model: PodGraphContinuousV3, bc_iters: int, lr: float, device: torch.device):
    """Fast 10-second GPU behavioral cloning from the 2-Role Combat Heuristic (Runner + Heavy-Shield Blocker/Escort)."""
    if bc_iters <= 0:
        return
    print(f"[BC WARMSTART v3] Cloning 2-Role Combat Heuristic (Runner + Heavy-Shield Blocker) for {bc_iters} iters...", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr * 2.5, weight_decay=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    pf, ef, lm = env.reset_all(424243, 0.35)
    B = pf.shape[0]
    t0 = time.time()
    model.train()
    for it in range(1, bc_iters + 1):
        loss_sum = 0.0
        for _ in range(8):
            da_t, tn_t, md_t = env.combat_heuristic_actions()
            x_p = pf.reshape(B * 2, 4, POD_DIM_V3)
            x_e = ef.reshape(B * 2, NUM_PAIRS, PAIR_DIM)
            x_l = lm.reshape(B * 2, 2, 3)
            y_da = da_t.reshape(B * 2, 2).clamp(-0.995, 0.995)
            y_tn = tn_t.reshape(B * 2, 2).clamp(0.005, 0.995)
            y_md = md_t.reshape(B * 2, 2)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                mu_a, mu_t, m_logits, _, _, plan_vec = model.forward(x_p, x_e, x_l)
                pred_da = torch.tanh(mu_a.float())
                pred_tn = 0.5 * (1.0 + torch.tanh(mu_t.float()))
                l_ang = F.smooth_l1_loss(pred_da, y_da)
                thr_mask = (y_md == 0).float()
                l_thr = (F.smooth_l1_loss(pred_tn, y_tn, reduction="none") * thr_mask).sum() / thr_mask.sum().clamp(min=1.0)
                # Upweight SHIELD/BOOST mode examples so combat shielding is learned crisply!
                w_md = torch.where(y_md == 2, 4.0, torch.where(y_md == 1, 2.0, 1.0))
                ce_per = F.cross_entropy(m_logits.reshape(-1, 3), y_md.reshape(-1), reduction="none")
                l_md = (ce_per * w_md.reshape(-1)).sum() / w_md.sum().clamp(min=1.0)
                loss = 2.0 * l_ang + 1.0 * l_thr + 1.0 * l_md
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            loss_sum += float(loss.item())

            da_step = (da_t + torch.randn_like(da_t) * 0.10).clamp(-1.0, 1.0).contiguous()
            tn_step = (tn_t + torch.randn_like(tn_t) * 0.10).clamp(0.0, 1.0).contiguous()
            pl_step = plan_vec.detach().float().reshape(B, 2, 2, PLAN_DIM).contiguous()
            pf, ef, lm, _, _, _, _ = env.step(da_step, tn_step, md_t.contiguous(), pl_step, 0.0, 0.35, 0, 0.0, 0.35)
        if it == 1 or it % 5 == 0 or it == bc_iters:
            print(f"  [BC v3 {it:2d}/{bc_iters}] loss={loss_sum/8:.4f} ({time.time()-t0:.1f}s)", flush=True)
    with torch.no_grad():
        model.log_std_ang.fill_(-1.00)
        model.log_std_thr.fill_(-0.85)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--num-envs", type=int, default=4096)
    ap.add_argument("--rollout-steps", type=int, default=64)
    ap.add_argument("--iters", type=int, default=800)
    ap.add_argument("--ppo-epochs", type=int, default=2)
    ap.add_argument("--minibatch-size", type=int, default=16384)
    ap.add_argument("--lr", type=float, default=3.5e-4)
    ap.add_argument("--d-node", type=int, default=96)
    ap.add_argument("--d-edge", type=int, default=32)
    ap.add_argument("--n-layers", type=int, default=2)
    ap.add_argument("--prestep-prob", type=float, default=0.35)
    ap.add_argument("--commit-drop-prob", type=float, default=0.35)
    ap.add_argument("--shape-start", type=float, default=0.18)
    ap.add_argument("--shape-end", type=float, default=0.0)
    ap.add_argument("--shape-zero-frac", type=float, default=0.50)
    ap.add_argument("--ent-coef", type=float, default=0.0025)
    ap.add_argument("--plan-coef", type=float, default=0.25)
    ap.add_argument("--bc-iters", type=int, default=30)
    ap.add_argument("--combat-frac", type=float, default=0.20, help="Fraction of Main envs always sparring 2-role combat heuristic")
    ap.add_argument("--pfsp-frac", type=float, default=0.25)
    ap.add_argument("--co-exploiter", action="store_true")
    ap.add_argument("--exp-intercept-bonus", type=float, default=0.06)
    ap.add_argument("--init-ckpt", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=20261225)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")

    src_dir = Path(__file__).resolve().parent
    t_comp = time.time()
    ext = load_mpr_cuda_v3(src_dir)
    print(f"[CUDA EXT v3] Compiled & loaded mpr_cuda_ext_v3 in {time.time()-t_comp:.1f}s on {torch.cuda.get_device_name(0)}", flush=True)

    env = ext.MprCudaEnvV3(args.num_envs)
    eval_env = ext.MprCudaEnvV3(min(2048, args.num_envs))

    model = PodGraphContinuousV3(args.d_node, args.d_edge, args.n_layers).to(device)
    if args.init_ckpt and args.init_ckpt.exists():
        ck = torch.load(args.init_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["state"])
        print(f"[INIT] Resumed v3 from {args.init_ckpt}", flush=True)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[MODEL v3] PodGraphContinuousV3 ({args.d_node}/{args.d_edge}/{args.n_layers}) params={n_params:,}", flush=True)

    if args.bc_iters > 0 and not (args.init_ckpt and args.init_ckpt.exists()):
        bc_warmstart_v3(env, model, args.bc_iters, args.lr, device)
        hw, hd, hl, hwr, shg = eval_vs_combat_heuristic(eval_env, model, steps=320)
        print(f"  [POST-BC v3 vs CombatHeuristic] {hw}-{hd}-{hl} ({hwr*100:.1f}%) | shields/game={shg:.1f}", flush=True)

    anchor = copy.deepcopy(model).eval()
    for p in anchor.parameters():
        p.requires_grad_(False)

    exploiter: Optional[PodGraphContinuousV3] = None
    exp_opt: Optional[torch.optim.Optimizer] = None
    if args.co_exploiter:
        exploiter = copy.deepcopy(model).to(device)
        exp_opt = torch.optim.AdamW(exploiter.parameters(), lr=args.lr * 0.65, eps=1e-5, weight_decay=1e-5)
        print(f"[LEAGUE v3] Live Intercept+Escort Exploiter ENABLED (bonus={args.exp_intercept_bonus})!", flush=True)

    pool: List[PodGraphContinuousV3] = [anchor]
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, eps=1e-5, weight_decay=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    B, T = args.num_envs, args.rollout_steps
    pf, ef, lm = env.reset_all(args.seed, args.prestep_prob)

    buf_pf = torch.empty((T, B, 2, 4, POD_DIM_V3), device=device, dtype=torch.float16)
    buf_ef = torch.empty((T, B, 2, NUM_PAIRS, PAIR_DIM), device=device, dtype=torch.float16)
    buf_lm = torch.empty((T, B, 2, 2, 3), device=device, dtype=torch.float16)
    buf_ua = torch.empty((T, B, 2, 2), device=device, dtype=torch.float32)
    buf_ut = torch.empty((T, B, 2, 2), device=device, dtype=torch.float32)
    buf_md = torch.empty((T, B, 2, 2), device=device, dtype=torch.int64)
    buf_lp = torch.empty((T, B, 2), device=device, dtype=torch.float32)
    buf_val = torch.empty((T, B, 2), device=device, dtype=torch.float32)
    buf_rew = torch.empty((T, B, 2), device=device, dtype=torch.float32)
    buf_done = torch.empty((T, B), device=device, dtype=torch.float32)
    buf_kin = torch.empty((T, B, 2, 2, KIN_DIM), device=device, dtype=torch.float16)
    buf_train_mask = torch.empty((T, B, 2), device=device, dtype=torch.bool)

    tot_games = 0
    best_score = -1.0
    t_start = time.time()

    for it in range(1, args.iters + 1):
        t_it = time.time()
        frac = (it - 1) / max(1, args.iters - 1)
        s_prog = min(1.0, frac / max(1e-6, args.shape_zero_frac))
        shape_w = args.shape_start * (1.0 - s_prog) + args.shape_end * s_prog
        cur_lr = args.lr * (0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        if exp_opt is not None:
            for pg in exp_opt.param_groups:
                pg["lr"] = cur_lr * 0.65

        train_exp_now = (exploiter is not None) and ((it % 8) in (7, 0))
        active_model = exploiter if train_exp_now else model
        active_opt = exp_opt if train_exp_now else opt
        step_ibonus = args.exp_intercept_bonus if train_exp_now else 0.0

        # Env layout for Main: [0 : n_sym] = Self-Play, [n_sym : B - n_comb] = PFSP/Exploiter, [B - n_comb : B] = CombatHeuristic!
        n_comb = 0 if train_exp_now else int(B * args.combat_frac)
        n_pfsp = 0 if train_exp_now else int(B * args.pfsp_frac)
        n_sym = B - n_comb - n_pfsp
        if n_pfsp > 0:
            if exploiter is not None and (it % 2 == 0):
                pfsp_opp = exploiter
            else:
                pfsp_opp = pool[np.random.randint(len(pool))]
        else:
            pfsp_opp = None

        games_it = 0
        wins_s0 = losses_s0 = draws_s0 = 0
        sh_cnt = 0

        active_model.eval()
        if train_exp_now:
            model.eval()
        if pfsp_opp is not None:
            pfsp_opp.eval()

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            for t in range(T):
                buf_pf[t] = pf.half()
                buf_ef[t] = ef.half()
                buf_lm[t] = lm.half()

                if train_exp_now:
                    da0, th0, md0, ua0, ut0, lp0, v0, pl0 = active_model.act(pf[:, 0], ef[:, 0], lm[:, 0])
                    da1, th1, md1, ua1, ut1, lp1, v1, pl1 = model.act(pf[:, 1], ef[:, 1], lm[:, 1])
                    d_ang = torch.stack([da0, da1], dim=1).contiguous()
                    thr = torch.stack([th0, th1], dim=1).contiguous()
                    md = torch.stack([md0, md1], dim=1).contiguous()
                    pl_in = torch.stack([pl0, pl1], dim=1).contiguous()
                    buf_ua[t, :, 0], buf_ua[t, :, 1] = ua0, ua1
                    buf_ut[t, :, 0], buf_ut[t, :, 1] = ut0, ut1
                    buf_md[t, :, 0], buf_md[t, :, 1] = md0, md1
                    buf_lp[t, :, 0], buf_lp[t, :, 1] = lp0, lp1
                    buf_val[t, :, 0], buf_val[t, :, 1] = v0, v1
                    buf_train_mask[t, :, 0] = True
                    buf_train_mask[t, :, 1] = False
                else:
                    pf_flat = pf.reshape(B * 2, 4, POD_DIM_V3)
                    ef_flat = ef.reshape(B * 2, NUM_PAIRS, PAIR_DIM)
                    lm_flat = lm.reshape(B * 2, 2, 3)
                    da_all, th_all, md_all, ua_all, ut_all, lp_all, v_all, pl_all = active_model.act(pf_flat, ef_flat, lm_flat)
                    d_ang = da_all.reshape(B, 2, 2)
                    thr = th_all.reshape(B, 2, 2)
                    md = md_all.reshape(B, 2, 2)
                    pl_in = pl_all.reshape(B, 2, 2, PLAN_DIM)
                    buf_ua[t] = ua_all.reshape(B, 2, 2)
                    buf_ut[t] = ut_all.reshape(B, 2, 2)
                    buf_md[t] = md_all.reshape(B, 2, 2)
                    buf_lp[t] = lp_all.reshape(B, 2)
                    buf_val[t] = v_all.reshape(B, 2)
                    buf_train_mask[t, :, 0] = True
                    buf_train_mask[t, :n_sym, 1] = True
                    buf_train_mask[t, n_sym:, 1] = False

                    if n_pfsp > 0 and pfsp_opp is not None:
                        s_a, s_b = n_sym, n_sym + n_pfsp
                        da1, th1, md1, _, _, _, _, pl1 = pfsp_opp.act(pf[s_a:s_b, 1], ef[s_a:s_b, 1], lm[s_a:s_b, 1])
                        d_ang[s_a:s_b, 1] = da1
                        thr[s_a:s_b, 1] = th1
                        md[s_a:s_b, 1] = md1
                        pl_in[s_a:s_b, 1] = pl1
                    d_ang = d_ang.contiguous()
                    thr = thr.contiguous()
                    md = md.contiguous()
                    pl_in = pl_in.contiguous()

                sh_cnt += int((md[:, 0] == 2).sum().item())
                pf, ef, lm, rew, done, winner, kin = env.step(
                    d_ang, thr, md, pl_in, shape_w, args.prestep_prob, n_comb, step_ibonus, args.commit_drop_prob
                )
                buf_rew[t] = rew
                buf_done[t] = done
                buf_kin[t] = kin.half()
                if done.any():
                    w = winner[done > 0.5]
                    games_it += int(w.numel())
                    wins_s0 += int((w == 0).sum().item())
                    losses_s0 += int((w == 1).sum().item())
                    draws_s0 += int((w == 2).sum().item())

            _, _, _, next_v, _, _ = active_model.forward(
                pf.reshape(B * 2, 4, POD_DIM_V3),
                ef.reshape(B * 2, NUM_PAIRS, PAIR_DIM),
                lm.reshape(B * 2, 2, 3),
            )
            next_v = next_v.reshape(B, 2).float()

        # Exact 4-turn Plan_GT from GPU rollout buffer (ZERO extra cost!)
        gt_role, gt_kin, gt_flags, gt_valid = compute_plan_gt_4turn(buf_kin, buf_done)
        gt_valid_sides = gt_valid.unsqueeze(-1).expand(T, B, 2)

        # GAE(0.99, 0.95)
        adv = torch.zeros_like(buf_rew)
        last_gae = torch.zeros((B, 2), device=device)
        for t in reversed(range(T)):
            not_done = (1.0 - buf_done[t]).unsqueeze(-1)
            nv = next_v if t == T - 1 else buf_val[t + 1]
            delta = buf_rew[t] + 0.99 * nv * not_done - buf_val[t]
            last_gae = delta + 0.99 * 0.95 * not_done * last_gae
            adv[t] = last_gae
        ret = adv + buf_val

        mask = buf_train_mask.reshape(-1)
        tr_pf = buf_pf.reshape(-1, 4, POD_DIM_V3)[mask]
        tr_ef = buf_ef.reshape(-1, NUM_PAIRS, PAIR_DIM)[mask]
        tr_lm = buf_lm.reshape(-1, 2, 3)[mask]
        tr_ua = buf_ua.reshape(-1, 2)[mask]
        tr_ut = buf_ut.reshape(-1, 2)[mask]
        tr_md = buf_md.reshape(-1, 2)[mask]
        tr_lp = buf_lp.reshape(-1)[mask]
        tr_adv = adv.reshape(-1)[mask]
        tr_ret = ret.reshape(-1)[mask]
        tr_prole = gt_role.reshape(-1, 2)[mask]
        tr_pkin = gt_kin.reshape(-1, 2, 4)[mask]
        tr_pflags = gt_flags.reshape(-1, 2, 4)[mask]
        tr_pval = gt_valid_sides.reshape(-1)[mask]

        tr_adv = (tr_adv - tr_adv.mean()) / (tr_adv.std() + 1e-8)
        N = tr_pf.shape[0]

        active_model.train()
        pg_sum = vf_sum = ent_sum = plan_sum = 0.0
        n_mb = 0
        for _ in range(args.ppo_epochs):
            perm = torch.randperm(N, device=device)
            for s in range(0, N, args.minibatch_size):
                idx = perm[s:s + args.minibatch_size]
                active_opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    new_lp, ent, new_v, plan_raw = active_model.evaluate_actions(
                        tr_pf[idx].float(), tr_ef[idx].float(), tr_lm[idx].float(),
                        tr_ua[idx], tr_ut[idx], tr_md[idx],
                    )
                    ratio = torch.exp((new_lp - tr_lp[idx]).clamp(-10.0, 10.0))
                    a_mb = tr_adv[idx]
                    pg_loss = torch.maximum(-a_mb * ratio, -a_mb * torch.clamp(ratio, 0.8, 1.2)).mean()
                    vf_loss = F.mse_loss(new_v, tr_ret[idx].clamp(-1.5, 1.5))
                    ent_loss = -ent.mean()

                    vm = tr_pval[idx]
                    if vm.any():
                        pr = plan_raw[vm]
                        l_role = F.cross_entropy(pr[..., :4].reshape(-1, 4), tr_prole[idx][vm].reshape(-1))
                        l_kin = F.smooth_l1_loss(torch.tanh(pr[..., 4:8]) * 2.0, tr_pkin[idx][vm])
                        l_flg = F.binary_cross_entropy_with_logits(pr[..., 8:11], tr_pflags[idx][vm][..., :3])
                        plan_loss = 0.4 * l_role + 1.0 * l_kin + 0.4 * l_flg
                    else:
                        plan_loss = new_v.sum() * 0.0

                    loss = pg_loss + 0.5 * vf_loss + args.ent_coef * ent_loss + args.plan_coef * plan_loss

                scaler.scale(loss).backward()
                scaler.unscale_(active_opt)
                torch.nn.utils.clip_grad_norm_(active_model.parameters(), 1.0)
                scaler.step(active_opt)
                scaler.update()

                pg_sum += float(pg_loss.item())
                vf_sum += float(vf_loss.item())
                ent_sum += float(ent.mean().item())
                plan_sum += float(plan_loss.item())
                n_mb += 1

        tot_games += games_it
        dt_it = time.time() - t_it
        gph = tot_games / max(1e-3, (time.time() - t_start) / 3600.0)
        role_tag = "EXP " if train_exp_now else "MAIN"
        wr_s0 = (wins_s0 + 0.5 * draws_s0) / max(1, wins_s0 + draws_s0 + losses_s0)
        sh_rate = sh_cnt / max(1, games_it)
        if it == 1 or it % 10 == 0 or (train_exp_now and it % 8 == 0) or it == args.iters:
            print(
                f"[Iter {it:4d}/{args.iters} {role_tag}] {dt_it:.2f}s | games={tot_games:,} ({gph:,.0f} g/hr) "
                f"| s0_wr={wr_s0*100:.1f}% sh={shape_w:.3f} sh/g={sh_rate:.1f} | pg={pg_sum/n_mb:.4f} vf={vf_sum/n_mb:.4f} "
                f"plan={plan_sum/n_mb:.3f} | std=({active_model.log_std_ang.exp().item():.2f},{active_model.log_std_thr.exp().item():.2f})",
                flush=True,
            )

        if train_exp_now and (it % 8 == 0) and (wins_s0 + draws_s0 + losses_s0 >= 200):
            if wr_s0 < 0.25 or wr_s0 > 0.62:
                exploiter.load_state_dict(model.state_dict())
                with torch.no_grad():
                    exploiter.log_std_ang.fill_(-0.90)
                    exploiter.log_std_thr.fill_(-0.80)
                print(f"  [LEAGUE v3] Reseeded Exploiter from Main (prev exp_wr={wr_s0*100:.1f}%)", flush=True)

        if it % 40 == 0:
            snap = copy.deepcopy(model).eval()
            for p in snap.parameters():
                p.requires_grad_(False)
            pool.append(snap)
            if len(pool) > 12:
                pool.pop(0)

        if it % args.eval_every == 0 or it == args.iters:
            hw, hd, hl, hwr, shg = eval_vs_combat_heuristic(eval_env, model, steps=340)
            bw, bd, bl, bwr = eval_head_to_head_v3(eval_env, model, anchor, steps=340)
            exp_str = ""
            if exploiter is not None:
                ew, ed, el, ewr = eval_head_to_head_v3(eval_env, exploiter, model, steps=260)
                exp_str = f" | Exp_vs_Main={ewr*100:.1f}%"
            print(
                f"  [EVAL Iter {it}] vs CombatHeur={hw}-{hd}-{hl} ({hwr*100:.1f}%, sh/g={shg:.1f}) "
                f"| vs Anchor={bw}-{bd}-{bl} ({bwr*100:.1f}%){exp_str}",
                flush=True,
            )
            ckpt_data = {"cfg": {"d_node": args.d_node, "d_edge": args.d_edge, "n_layers": args.n_layers},
                         "iter": it, "games": tot_games, "combat_wr": hwr, "anchor_wr": bwr,
                         "shields_per_game": shg, "state": model.state_dict()}
            torch.save(ckpt_data, args.out_dir / "latest.pt")
            model.export_pgc3(args.out_dir / "latest.pgc3")
            score = 0.55 * hwr + 0.45 * bwr
            if score >= best_score:
                best_score = score
                torch.save(ckpt_data, args.out_dir / "best.pt")
                model.export_pgc3(args.out_dir / "best.pgc3")
                print(f"  [SAVE] NEW BEST -> {args.out_dir / 'best.pgc3'} (combat={hwr*100:.1f}% anchor={bwr*100:.1f}% sh/g={shg:.1f})", flush=True)


if __name__ == "__main__":
    main()
