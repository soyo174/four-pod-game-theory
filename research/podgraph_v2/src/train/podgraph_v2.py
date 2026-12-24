"""PyTorch PodGraph-v2: Plan-Conditioned Four-Pod Relational Network.

Matches F:/MPR/src/proposer/podgraph_v2_backend.hpp bit-for-bit and exports `.pgv2`
binary weights directly loadable by C++ PodGraphV2Backend::loadBinary().
"""
from __future__ import annotations
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

V2_POD_DIM = 64
V2_PAIR_DIM = 32
V2_NUM_PODS = 4
V2_NUM_PAIRS = 12
V2_PLAN_DIM = 16
V2_QUERY_DIM = 32
V2_ACT_FEAT_DIM = 16

PAIR_SRC = (0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3)
PAIR_DST = (1, 2, 3, 0, 2, 3, 0, 1, 3, 0, 1, 2)
MATE_EDGE_IDX = (0, 3, 8, 11)
OPP_EDGE_0 = (1, 4, 6, 9)
OPP_EDGE_1 = (2, 5, 7, 10)

POD_MIRROR_IDX = (2, 4, 7, 10, 13, 16, 19, 22, 24, 26, 46, 62)
PAIR_MIRROR_IDX = (1, 3, 10, 20, 29)
PLAN_MIRROR_IDX = (5, 7)  # lateral t+4 delta pos & vel

V118_MIRROR_POD_ACT = (2, 1, 0, 4, 3, 5, 6)
JOINT_MIRROR_PERM_49 = tuple(
    V118_MIRROR_POD_ACT[i] * 7 + V118_MIRROR_POD_ACT[j] for i in range(7) for j in range(7)
)
SLOT_MIRROR_PERM_98 = JOINT_MIRROR_PERM_49 + tuple(49 + x for x in JOINT_MIRROR_PERM_49)


def hard_sigmoid(x: torch.Tensor) -> torch.Tensor:
    return torch.clamp((x + 3.0) * (1.0 / 6.0), 0.0, 1.0)


def hard_swish(x: torch.Tensor) -> torch.Tensor:
    return x * hard_sigmoid(x)


@dataclass
class PodGraphV2Config:
    H: int = 96
    R: int = 32
    L: int = 2
    val_hidden: int = 64
    pol_hidden: int = 96
    intent_dim: int = 32
    plan_hidden: int = 32

    @classmethod
    def fast(cls) -> "PodGraphV2Config":
        return cls(H=64, R=32, L=2, val_hidden=64, pol_hidden=64, intent_dim=32, plan_hidden=32)

    @classmethod
    def std(cls) -> "PodGraphV2Config":
        return cls(H=96, R=32, L=2, val_hidden=64, pol_hidden=96, intent_dim=32, plan_hidden=32)


class PodGraphV2(nn.Module):
    def __init__(self, cfg: PodGraphV2Config):
        super().__init__()
        self.cfg = cfg
        H, R, L, I = cfg.H, cfg.R, cfg.L, cfg.intent_dim
        assert H % R == 0, "H must be a multiple of R"

        self.lin_pod = nn.Linear(V2_POD_DIM, H)
        self.lin_pair = nn.Linear(V2_PAIR_DIM, R)
        self.lin_mate = nn.ModuleList([nn.Linear(H + R, H) for _ in range(L)])
        self.lin_opp = nn.ModuleList([nn.Linear(H + R, H) for _ in range(L)])
        self.lin_team = nn.Linear(4 * H, H)

        # Strictly anti-symmetric Value head
        self.lin_val = nn.Linear(2 * H, cfg.val_hidden)
        self.val_w = nn.Parameter(torch.zeros(cfg.val_hidden))
        self.val_d = nn.Parameter(torch.zeros(cfg.val_hidden))
        self.val_bias_w = nn.Parameter(torch.zeros(1))
        self.val_bias_d = nn.Parameter(torch.zeros(1))
        self.val_prog_skip = nn.Parameter(torch.tensor(0.10))

        # Team Tactical Intent -> Explicit Future Plan -> Plan-Conditioned Policy (Track A)
        self.lin_intent = nn.Linear(H, I)
        self.lin_plan1 = nn.Linear(H + I, cfg.plan_hidden)
        self.lin_plan2 = nn.Linear(cfg.plan_hidden, V2_PLAN_DIM)
        self.lin_pol1 = nn.Linear(3 * H + I + 2 * V2_PLAN_DIM, cfg.pol_hidden)
        self.lin_pol2 = nn.Linear(cfg.pol_hidden, 50)

        # Track B: Action-Conditioned Candidate Scorer
        self.lin_query = nn.Linear(H + I + 2 * V2_PLAN_DIM, V2_QUERY_DIM)
        self.lin_act1 = nn.Linear(V2_ACT_FEAT_DIM, V2_QUERY_DIM)
        self.lin_act2 = nn.Linear(V2_QUERY_DIM, V2_QUERY_DIM)
        self.lin_syn = nn.Linear(V2_QUERY_DIM, V2_QUERY_DIM)

        # Training-only auxiliary head (discarded on export)
        self.aux_head = nn.Sequential(nn.Linear(2 * H, 64), nn.SiLU(), nn.Linear(64, 12))

        nn.init.normal_(self.val_w, std=0.05)
        nn.init.normal_(self.val_d, std=0.05)

    def forward(
        self, x_pod: torch.Tensor, x_pair: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        # x_pod: [B, 4, 64], x_pair: [B, 12, 32]
        cfg = self.cfg
        H, R = cfg.H, cfg.R
        rep = H // R

        h = hard_swish(self.lin_pod(x_pod))     # [B, 4, H]
        e = hard_swish(self.lin_pair(x_pair))   # [B, 12, R]
        e_rep = e.repeat(1, 1, rep)             # [B, 12, H]
        e_gate = hard_sigmoid(e_rep)

        dst_idx = torch.tensor(PAIR_DST, device=x_pod.device, dtype=torch.long)
        mate_idx = torch.tensor(MATE_EDGE_IDX, device=x_pod.device, dtype=torch.long)
        opp0_idx = torch.tensor(OPP_EDGE_0, device=x_pod.device, dtype=torch.long)
        opp1_idx = torch.tensor(OPP_EDGE_1, device=x_pod.device, dtype=torch.long)

        for l in range(cfg.L):
            h_dst = h[:, dst_idx, :]                            # [B, 12, H]
            msg = torch.cat([h_dst * e_gate, e], dim=-1)        # [B, 12, H+R]
            a = self.lin_mate[l](msg[:, mate_idx, :])           # [B, 4, H]
            m0 = msg[:, opp0_idx, :]
            m1 = msg[:, opp1_idx, :]
            opp_agg = 0.5 * (0.5 * (m0 + m1) + torch.maximum(m0, m1))
            b = self.lin_opp[l](opp_agg)                        # [B, 4, H]
            h = h + (a + b) * hard_sigmoid(a - b)

        a_t = torch.cat([h[:, 0] + h[:, 1], torch.abs(h[:, 0] - h[:, 1])], dim=-1)  # [B, 2H]
        a_u = torch.cat([h[:, 2] + h[:, 3], torch.abs(h[:, 2] - h[:, 3])], dim=-1)  # [B, 2H]
        e_t = hard_swish(self.lin_team(torch.cat([a_t, a_u], dim=-1)))              # [B, H]
        e_u = hard_swish(self.lin_team(torch.cat([a_u, a_t], dim=-1)))              # [B, H]

        # Strictly anti-symmetric W/D/L value
        u_tu = hard_swish(self.lin_val(torch.cat([e_t, e_u], dim=-1)))              # [B, val_h]
        u_ut = hard_swish(self.lin_val(torch.cat([e_u, e_t], dim=-1)))              # [B, val_h]
        prog_diff = x_pod[:, 0, 49]
        w = torch.matmul(u_tu, self.val_w) + self.val_bias_w + self.val_prog_skip * prog_diff
        l_logit = torch.matmul(u_ut, self.val_w) + self.val_bias_w - self.val_prog_skip * prog_diff
        d_logit = torch.matmul(u_tu + u_ut, self.val_d) + self.val_bias_d
        wdl_logits = torch.stack([w, d_logit, l_logit], dim=-1)                     # [B, 3]
        wdl_probs = F.softmax(wdl_logits, dim=-1)
        value = wdl_probs[:, 0] - wdl_probs[:, 2]                                   # [B]

        # Team Tactical Intent z_T, z_U -> Explicit 16-dim Plan for all 4 pods
        z_t = hard_swish(self.lin_intent(e_t))                                      # [B, I]
        z_u = hard_swish(self.lin_intent(e_u))                                      # [B, I]
        z_per_pod = torch.stack([z_t, z_t, z_u, z_u], dim=1)                        # [B, 4, I]
        plan_in = torch.cat([h, z_per_pod], dim=-1)                                 # [B, 4, H+I]
        plans = self.lin_plan2(hard_swish(self.lin_plan1(plan_in)))                 # [B, 4, 16]

        # Plan-Conditioned Discrete Policy for acting team 0 in BOTH ordered branches: (0,1) & (1,0)
        pol_in_01 = torch.cat([e_t, z_t, h[:, 0], h[:, 1], plans[:, 0], plans[:, 1]], dim=-1)
        pol_in_10 = torch.cat([e_t, z_t, h[:, 1], h[:, 0], plans[:, 1], plans[:, 0]], dim=-1)
        pol_01 = self.lin_pol2(hard_swish(self.lin_pol1(pol_in_01)))                # [B, 50]
        pol_10 = self.lin_pol2(hard_swish(self.lin_pol1(pol_in_10)))                # [B, 50]

        aux_logits = self.aux_head(torch.cat([e_t, e_u], dim=-1))                   # [B, 12]
        return {
            "wdl_logits": wdl_logits,
            "value": value,
            "plans": plans,
            "pol_01": pol_01,
            "pol_10": pol_10,
            "aux_logits": aux_logits,
        }

    def export_pgv2(self, path: Path) -> int:
        """Export exact float32 weights matching C++ PodGraphV2Backend::loadBinary()."""
        cfg = self.cfg
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        n_params = 0
        with path.open("wb") as fp:
            fp.write(b"PGV2")
            fp.write(struct.pack(
                "<8i", 1, cfg.H, cfg.R, cfg.L, cfg.val_hidden, cfg.pol_hidden, cfg.intent_dim,
                cfg.plan_hidden
            ))

            def write_arr(t: torch.Tensor):
                nonlocal n_params
                arr = t.detach().cpu().to(torch.float32).contiguous().numpy()
                n_params += arr.size
                fp.write(arr.tobytes())

            def write_lin(layer: nn.Linear):
                write_arr(layer.weight)
                write_arr(layer.bias)

            write_lin(self.lin_pod)
            write_lin(self.lin_pair)
            for l in range(cfg.L):
                write_lin(self.lin_mate[l])
                write_lin(self.lin_opp[l])
            write_lin(self.lin_team)
            write_lin(self.lin_val)
            write_arr(self.val_w)
            write_arr(self.val_d)
            scalars = torch.stack([
                self.val_bias_w.squeeze(), self.val_bias_d.squeeze(), self.val_prog_skip.squeeze()
            ])
            write_arr(scalars)
            write_lin(self.lin_intent)
            write_lin(self.lin_plan1)
            write_lin(self.lin_plan2)
            write_lin(self.lin_pol1)
            write_lin(self.lin_pol2)
            write_lin(self.lin_query)
            write_lin(self.lin_act1)
            write_lin(self.lin_act2)
            write_lin(self.lin_syn)
        return n_params

    def export_pgv2q(self, path: Path) -> int:
        """Export per-channel INT8 + FP16 scale/bias weights (`PGQ2`) for AVX2 PodGraphV2Avx2Backend."""
        cfg = self.cfg
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        chunks = [
            b"PGQ2",
            struct.pack(
                "<8i", 1, cfg.H, cfg.R, cfg.L, cfg.val_hidden, cfg.pol_hidden, cfg.intent_dim,
                cfg.plan_hidden,
            ),
        ]

        def pack_qlin(layer: nn.Linear):
            w = layer.weight.detach().cpu().to(torch.float32).contiguous().numpy()  # [out, in]
            b = layer.bias.detach().cpu().to(torch.float32).contiguous().numpy()    # [out]
            peak = np.max(np.abs(w), axis=1)
            scale = peak / 127.0
            inv = np.where(peak > 0.0, 127.0 / peak, 0.0)[:, None]
            wq = np.clip(np.rint(w * inv), -127, 127).astype(np.int8)
            chunks.append(wq.tobytes())
            chunks.append(scale.astype(np.float16).tobytes())
            chunks.append(b.astype(np.float16).tobytes())

        pack_qlin(self.lin_pod)
        pack_qlin(self.lin_pair)
        for l in range(cfg.L):
            pack_qlin(self.lin_mate[l])
            pack_qlin(self.lin_opp[l])
        pack_qlin(self.lin_team)
        pack_qlin(self.lin_val)
        chunks.append(self.val_w.detach().cpu().to(torch.float32).contiguous().numpy().tobytes())
        chunks.append(self.val_d.detach().cpu().to(torch.float32).contiguous().numpy().tobytes())
        scalars = torch.stack([
            self.val_bias_w.squeeze(), self.val_bias_d.squeeze(), self.val_prog_skip.squeeze()
        ]).detach().cpu().to(torch.float32).contiguous().numpy()
        chunks.append(scalars.tobytes())
        pack_qlin(self.lin_intent)
        pack_qlin(self.lin_plan1)
        pack_qlin(self.lin_plan2)
        pack_qlin(self.lin_pol1)
        pack_qlin(self.lin_pol2)
        pack_qlin(self.lin_query)
        pack_qlin(self.lin_act1)
        pack_qlin(self.lin_act2)
        pack_qlin(self.lin_syn)
        payload = b"".join(chunks)
        path.write_bytes(payload)
        return len(payload)


def grouped_policy_loss(
    pol_01: torch.Tensor,
    pol_10: torch.Tensor,
    slot_group: torch.Tensor,  # [B, 98] int8 (-1 illegal, 0..G-1 group)
    pi_group: torch.Tensor,    # [B, 98] float32 target mass per group
    pi_valid: torch.Tensor,    # [B] bool
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact physical-command grouped cross-entropy over both ordered role branches (SPEC 3.2)."""
    valid_idx = torch.nonzero(pi_valid, as_tuple=False).squeeze(-1)
    if valid_idx.numel() == 0:
        zero = pol_01.sum() * 0.0
        return zero, zero

    p01 = pol_01[valid_idx].float()
    p10 = pol_10[valid_idx].float()
    sg = slot_group[valid_idx].long()     # [M, 98]
    pi = pi_group[valid_idx].float()      # [M, 98]

    legal = sg >= 0
    leg0 = legal[:, :49]
    leg1 = legal[:, 49:]
    has0 = leg0.any(dim=-1)
    has1 = leg1.any(dim=-1)

    # Role branch weights
    role_logits = torch.stack([p01[:, 0], p10[:, 0]], dim=-1)
    role_mask = torch.stack([has0, has1], dim=-1)
    role_logits = role_logits.masked_fill(~role_mask, -1e9)
    role_p = F.softmax(role_logits, dim=-1)  # [M, 2]

    act0 = F.softmax(p01[:, 1:].masked_fill(~leg0, -1e9), dim=-1) * leg0.float()
    act1 = F.softmax(p10[:, 1:].masked_fill(~leg1, -1e9), dim=-1) * leg1.float()
    slot_p = torch.cat([role_p[:, 0:1] * act0, role_p[:, 1:2] * act1], dim=-1)  # [M, 98]

    # Scatter-sum probabilities of identical physical commands into group probabilities
    grp_p = torch.zeros_like(slot_p)
    safe_sg = sg.clamp(min=0)
    grp_p.scatter_add_(1, safe_sg, slot_p * legal.float())

    ce = -(pi * torch.log(grp_p.clamp(min=1e-7))).sum(dim=-1).mean()
    # Top-1 agreement
    top1 = (grp_p.argmax(dim=-1) == pi.argmax(dim=-1)).float().mean()
    return ce, top1
