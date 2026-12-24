"""GPU-Resident Dual-Model CUDA Trainer for PodGraph-v2 (Fast 64/32/2 & Std 96/32/2).

Saturates 4 GB GTX 1650 VRAM & compute while hiding 5400 RPM HDD I/O:
  - Uploads each compact FP16/INT8 chunk (~1.16 GB) ONCE directly into GPU VRAM (`GpuChunk`),
    eliminating 100% of per-batch PCIe transfers and CPU numpy gathering!
  - `--arch both` trains BOTH `Fast (64/32/2)` AND `Std (96/32/2)` on the SAME GPU-resident chunk
    in one pass -> cuts HDD reads by 50%, uses ~3.0-3.6 GB / 4.0 GB VRAM, pegs GPU at ~95-99%!
  - Background HDD thread prefetches chunk k+1 into RAM while GPU rips through chunk k at 128 GB/s.
  - Full GPU-side shuffling (`torch.randperm` on CUDA) + `batch=4096` + AMP FP16 autocast.
  - Exports `.pgv2` (FP32), `.pgv2q` (per-channel INT8 AVX2), and `.pt` on every new best dev checkpoint!
"""
from __future__ import annotations
import argparse
import gc
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from podgraph_v2 import (
    PAIR_MIRROR_IDX,
    PLAN_MIRROR_IDX,
    POD_MIRROR_IDX,
    SLOT_MIRROR_PERM_98,
    PodGraphV2,
    PodGraphV2Config,
    grouped_policy_loss,
)

SAMPLE_F32_DTYPE = np.dtype([
    ("gameId", "<u4"),
    ("turn", "<u2"),
    ("split", "u1"),
    ("side", "u1"),
    ("isFull", "u1"),
    ("wdlClass", "u1"),
    ("piValid", "u1"),
    ("hasPlanGt", "u1"),
    ("qRoot", "<f4"),
    ("xPod", "<f4", (4, 64)),
    ("xPair", "<f4", (12, 32)),
    ("slotGroup", "i1", (98,)),
    ("piGroup", "<f4", (98,)),
    ("planGt", "<f4", (4, 12)),
    ("auxGt", "<f4", (12,)),
    ("auxValid", "<u2"),
    ("pad0", "<u2"),
])

SAMPLE_F16_DTYPE = np.dtype([
    ("gameId", "<u4"),
    ("turn", "<u2"),
    ("split", "u1"),
    ("side", "u1"),
    ("isFull", "u1"),
    ("wdlClass", "u1"),
    ("piValid", "u1"),
    ("hasPlanGt", "u1"),
    ("qRoot", "<f4"),
    ("xPod", "<f2", (4, 64)),
    ("xPair", "<f2", (12, 32)),
    ("slotGroup", "i1", (98,)),
    ("nPi", "u1"),
    ("piIdx", "u1", (24,)),
    ("piVal", "<u2", (24,)),
    ("planGt", "<f2", (4, 12)),
    ("auxGt", "<f2", (12,)),
    ("auxValid", "<u2"),
    ("pad", "u1", (3,)),
])
assert SAMPLE_F16_DTYPE.itemsize == 1592


def load_chunk(path: Path) -> Tuple[str, np.ndarray]:
    with path.open("rb") as fp:
        hdr = fp.read(20)
        magic, ver, rec_size, count = struct.unpack("<4sIIQ", hdr)
        if magic == b"PV2B" and ver == 1:
            assert rec_size == SAMPLE_F32_DTYPE.itemsize
            return "f32", np.fromfile(fp, dtype=SAMPLE_F32_DTYPE, count=count)
        if magic == b"PV2H" and ver == 2:
            assert rec_size == SAMPLE_F16_DTYPE.itemsize
            return "f16", np.fromfile(fp, dtype=SAMPLE_F16_DTYPE, count=count)
        raise ValueError(f"Unsupported header {magic!r} v{ver} in {path}")


class GpuChunk:
    """Whole chunk stored natively in compact FP16/UINT8/INT8 tensors directly inside GPU VRAM (~1.16 GB)."""

    def __init__(self, kind: str, arr: np.ndarray, device: torch.device):
        self.kind = kind
        self.n = len(arr)
        self.device = device
        # Direct native-dtype upload (no float16->float32 expansion until mini-batch slice on GPU!)
        self.xPod = torch.from_numpy(np.ascontiguousarray(arr["xPod"])).to(device, non_blocking=True)
        self.xPair = torch.from_numpy(np.ascontiguousarray(arr["xPair"])).to(device, non_blocking=True)
        self.wdl = torch.from_numpy(np.ascontiguousarray(arr["wdlClass"])).to(device, non_blocking=True)
        self.qRoot = torch.from_numpy(np.ascontiguousarray(arr["qRoot"])).to(device, non_blocking=True)
        self.slotGroup = torch.from_numpy(np.ascontiguousarray(arr["slotGroup"])).to(device, non_blocking=True)
        self.piValid = torch.from_numpy(np.ascontiguousarray(arr["piValid"])).to(device, non_blocking=True)
        self.planGt = torch.from_numpy(np.ascontiguousarray(arr["planGt"])).to(device, non_blocking=True)
        self.hasPlan = torch.from_numpy(np.ascontiguousarray(arr["hasPlanGt"])).to(device, non_blocking=True)
        self.auxGt = torch.from_numpy(np.ascontiguousarray(arr["auxGt"])).to(device, non_blocking=True)
        # Store uint16 as int16 bit-identical (zero expansion!) and mask with 0xFFFF on GPU
        self.auxValid = torch.from_numpy(np.ascontiguousarray(arr["auxValid"].view(np.int16))).to(device, non_blocking=True)
        if kind == "f32":
            self.piGroup = torch.from_numpy(np.ascontiguousarray(arr["piGroup"])).to(device, non_blocking=True)
        else:
            self.nPi = torch.from_numpy(np.ascontiguousarray(arr["nPi"])).to(device, non_blocking=True)
            self.piIdx = torch.from_numpy(np.ascontiguousarray(arr["piIdx"])).to(device, non_blocking=True)
            self.piVal = torch.from_numpy(np.ascontiguousarray(arr["piVal"].view(np.int16))).to(device, non_blocking=True)

    def slice_batch(self, idx: torch.Tensor, arange24: torch.Tensor):
        xp = self.xPod[idx]
        xe = self.xPair[idx]
        if xp.dtype != torch.float32:
            xp = xp.float()
            xe = xe.float()
        wdl = self.wdl[idx].long()
        qr = self.qRoot[idx]
        sg = self.slotGroup[idx]
        pv = self.piValid[idx].bool()
        pl = self.planGt[idx].float()
        hp = self.hasPlan[idx]
        ag = self.auxGt[idx].float()
        av = self.auxValid[idx].int() & 0xFFFF
        if self.kind == "f32":
            pg = self.piGroup[idx]
        else:
            B = idx.numel()
            n_pi = self.nPi[idx].long()
            pi_idx = self.piIdx[idx].long()
            pi_val = (self.piVal[idx].int() & 0xFFFF).float() * (1.0 / 65535.0)
            mask = arange24.unsqueeze(0) < n_pi.unsqueeze(1)
            pg = torch.zeros((B, 98), dtype=torch.float32, device=self.device)
            pg.scatter_add_(1, pi_idx.clamp(0, 97), pi_val * mask.float())
            s = pg.sum(dim=-1, keepdim=True)
            pg = torch.where(s > 1e-6, pg / s.clamp(min=1e-6), pg)
        return xp, xe, wdl, qr, sg, pg, pv, pl, hp, ag, av


class AugHelper:
    def __init__(self, device: torch.device):
        self.pod_idx = torch.tensor(POD_MIRROR_IDX, device=device, dtype=torch.long)
        self.pair_idx = torch.tensor(PAIR_MIRROR_IDX, device=device, dtype=torch.long)
        self.plan_idx = torch.tensor(PLAN_MIRROR_IDX, device=device, dtype=torch.long)
        self.perm = torch.tensor(SLOT_MIRROR_PERM_98, device=device, dtype=torch.long)
        self.arange12 = torch.arange(12, device=device)
        self.arange24 = torch.arange(24, device=device)

    def apply(
        self,
        x_pod: torch.Tensor,
        x_pair: torch.Tensor,
        slot_group: torch.Tensor,
        plan_gt: torch.Tensor,
        commit_drop_prob: float,
        mirror_prob: float,
    ):
        B = x_pod.size(0)
        dev = x_pod.device
        if commit_drop_prob > 0.0:
            drop_mask = torch.rand(B, device=dev) < commit_drop_prob
            if drop_mask.any():
                x_pod[drop_mask, :, 58:64] = 0.0
        if mirror_prob > 0.0:
            m_mask = torch.rand(B, device=dev) < mirror_prob
            if m_mask.any():
                xp_m = x_pod[m_mask]
                xp_m[:, :, self.pod_idx] = -xp_m[:, :, self.pod_idx]
                x_pod[m_mask] = xp_m
                xe_m = x_pair[m_mask]
                xe_m[:, :, self.pair_idx] = -xe_m[:, :, self.pair_idx]
                x_pair[m_mask] = xe_m
                pl_m = plan_gt[m_mask]
                pl_m[:, :, self.plan_idx] = -pl_m[:, :, self.plan_idx]
                plan_gt[m_mask] = pl_m
                slot_group = slot_group.clone()
                slot_group[m_mask] = slot_group[m_mask][:, self.perm]
        return x_pod, x_pair, slot_group, plan_gt


def compute_losses(
    out: dict,
    wdl: torch.Tensor,
    q_root: torch.Tensor,
    slot_group: torch.Tensor,
    pi_group: torch.Tensor,
    pi_valid: torch.Tensor,
    plan_gt: torch.Tensor,
    has_plan: torch.Tensor,
    aux_gt: torch.Tensor,
    aux_valid: torch.Tensor,
    arange12: torch.Tensor,
    lambda_v: float,
    lambda_q: float,
    pol_weight: float = 1.0,
):
    ce_wdl = F.cross_entropy(out["wdl_logits"].float(), wdl)
    val_f = out["value"].float()
    mse_q = F.mse_loss(val_f, q_root)
    z_signed = 1.0 - wdl.float()
    mse_z = F.mse_loss(val_f, z_signed)

    pol_ce, top1 = grouped_policy_loss(out["pol_01"], out["pol_10"], slot_group, pi_group, pi_valid)

    plan_mask = has_plan > 0
    if plan_mask.any():
        p_pred = out["plans"][plan_mask, :, :12].float()
        p_true = plan_gt[plan_mask]
        role_tgt = p_true[:, :, :4].argmax(dim=-1).reshape(-1)
        role_ce = F.cross_entropy(p_pred[:, :, :4].reshape(-1, 4), role_tgt)
        traj_huber = F.smooth_l1_loss(p_pred[:, :, 4:12], p_true[:, :, 4:12])
        plan_loss = 0.5 * role_ce + traj_huber
    else:
        plan_loss = val_f.sum() * 0.0

    bits = ((aux_valid.unsqueeze(-1).long() >> arange12) & 1).float()
    denom = bits.sum().clamp(min=1.0)
    aux_bce = (
        F.binary_cross_entropy_with_logits(out["aux_logits"].float(), aux_gt.clamp(0.0, 1.0), reduction="none") * bits
    ).sum() / denom

    total = lambda_v * ce_wdl + lambda_q * mse_q + pol_weight * pol_ce + 0.35 * plan_loss + 0.15 * aux_bce
    return total, {
        "ce_wdl": ce_wdl.item(),
        "mse_q": mse_q.item(),
        "mse_z": mse_z.item(),
        "pol_ce": pol_ce.item(),
        "top1": top1.item(),
        "plan": plan_loss.item(),
    }


class ModelRunner:
    def __init__(self, name: str, cfg: PodGraphV2Config, out_path: Path, lr: float, epochs: int,
                 device: torch.device, resume_path: Path | None = None):
        self.name = name
        self.cfg = cfg
        self.out_path = out_path
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.model = PodGraphV2(cfg).to(device)
        if resume_path and resume_path.exists():
            ck = torch.load(resume_path, map_location=device, weights_only=False)
            self.model.load_state_dict(ck["state"])
            print(f"[{name}] Resumed weights from {resume_path}", flush=True)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        self.sched = torch.optim.lr_scheduler.CosineAnnealingLR(self.opt, T_max=max(1, epochs))
        self.scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
        self.best_dev = 1e9
        self.tr_loss_sum = 0.0
        self.steps = 0


def eval_models_on_dev(
    runners: List[ModelRunner],
    dev_cpu: List[Tuple[str, np.ndarray]],
    batch_size: int,
    device: torch.device,
    aug: AugHelper,
    lv: float,
    lq: float,
) -> Dict[str, Dict[str, float]]:
    results = {
        r.name: {"ce_wdl": 0.0, "mse_q": 0.0, "mse_z": 0.0, "pol_ce": 0.0, "top1": 0.0, "plan": 0.0, "vs": 0, "ps": 0}
        for r in runners
    }
    for r in runners:
        r.model.eval()
    with torch.no_grad():
        for kind, arr in dev_cpu:
            gc_dev = GpuChunk(kind, arr, device)
            for s in range(0, gc_dev.n, batch_size):
                idx = torch.arange(s, min(gc_dev.n, s + batch_size), device=device)
                xp, xe, wdl, qr, sg, pg, pv, pl, hp, ag, av = gc_dev.slice_batch(idx, aug.arange24)
                has_pv = bool(pv.any().item())
                for r in runners:
                    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                        out = r.model(xp, xe)
                        _, m = compute_losses(out, wdl, qr, sg, pg, pv, pl, hp, ag, av, aug.arange12, lv, lq)
                    a = results[r.name]
                    a["ce_wdl"] += m["ce_wdl"]
                    a["mse_q"] += m["mse_q"]
                    a["mse_z"] += m["mse_z"]
                    a["plan"] += m["plan"]
                    a["vs"] += 1
                    if has_pv:
                        a["pol_ce"] += m["pol_ce"]
                        a["top1"] += m["top1"]
                        a["ps"] += 1
            del gc_dev
            if device.type == "cuda":
                torch.cuda.empty_cache()
    for name, a in results.items():
        for k in ("ce_wdl", "mse_q", "mse_z", "plan"):
            a[k] /= max(1, a["vs"])
        for k in ("pol_ce", "top1"):
            a[k] /= max(1, a["ps"])
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--arch", choices=["fast", "std", "both"], default="both")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=2.2e-3)
    ap.add_argument("--pol-weight", type=float, default=1.0)
    ap.add_argument("--out", type=Path, required=True, help="Output .pgv2 path (or prefix when --arch both)")
    ap.add_argument("--resume-fast", type=Path, default=None)
    ap.add_argument("--resume-std", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=20261224)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    aug = AugHelper(device)

    train_files: List[Path] = []
    dev_cpu: List[Tuple[str, np.ndarray]] = []
    single_train: Tuple[str, np.ndarray] | None = None

    if args.data.is_dir():
        train_files = sorted(args.data.glob("train_*.prepv2h"))
        dev_files = sorted(args.data.glob("dev_*.prepv2h"))
        assert train_files, f"No train_*.prepv2h found in {args.data}"
        if dev_files:
            for df in dev_files:
                dev_cpu.append(load_chunk(df))
        else:
            dev_cpu.append(load_chunk(train_files.pop()))
        dev_n = sum(len(a) for _, a in dev_cpu)
        print(
            f"GPU-Resident Dual Trainer: {len(train_files)} train chunks (async HDD prefetch -> VRAM), "
            f"{dev_n:,} dev samples, batch={args.batch}, arch={args.arch} on {device}",
            flush=True,
        )
    else:
        kind, arr = load_chunk(args.data)
        train_mask = arr["split"] == 0
        dev_mask = arr["split"] == 1
        if not dev_mask.any():
            gids = np.unique(arr["gameId"])
            dev_gids = set(gids[max(1, int(len(gids) * 0.9)):])
            dev_mask = np.isin(arr["gameId"], list(dev_gids))
            train_mask = ~dev_mask
        single_train = (kind, arr[train_mask])
        dev_cpu = [(kind, arr[dev_mask])]

    runners: List[ModelRunner] = []
    if args.arch == "both":
        base_dir = args.out.parent
        runners.append(ModelRunner("Fast", PodGraphV2Config.fast(), base_dir / "pgv2_fast_full.pgv2",
                                   args.lr, args.epochs, device, args.resume_fast))
        runners.append(ModelRunner("Std ", PodGraphV2Config.std(), base_dir / "pgv2_std_full.pgv2",
                                   args.lr, args.epochs, device, args.resume_std))
    elif args.arch == "fast":
        runners.append(ModelRunner("Fast", PodGraphV2Config.fast(), args.out,
                                   args.lr, args.epochs, device, args.resume_fast))
    else:
        runners.append(ModelRunner("Std ", PodGraphV2Config.std(), args.out,
                                   args.lr, args.epochs, device, args.resume_std))

    rng = np.random.default_rng(args.seed)
    chunk_io_pool = ThreadPoolExecutor(max_workers=1)

    for ep in range(1, args.epochs + 1):
        ep_t0 = time.time()
        late = ep > int(args.epochs * 0.7)
        lv, lq = (0.60, 1.0) if late else (0.25, 2.0)

        for r in runners:
            r.model.train()
            r.tr_loss_sum = 0.0
            r.steps = 0

        def train_gpu_chunk(kind: str, arr: np.ndarray):
            # Upload entire ~1.16 GB chunk ONCE into GTX 1650 VRAM, then train ALL models from VRAM!
            gc_tr = GpuChunk(kind, arr, device)
            perm = torch.randperm(gc_tr.n, device=device)
            for s in range(0, gc_tr.n, args.batch):
                idx = perm[s:s + args.batch]
                xp, xe, wdl, qr, sg, pg, pv, pl, hp, ag, av = gc_tr.slice_batch(idx, aug.arange24)
                xp, xe, sg, pl = aug.apply(xp, xe, sg, pl, commit_drop_prob=0.40, mirror_prob=0.50)
                for r in runners:
                    r.opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                        out = r.model(xp, xe)
                        loss, _ = compute_losses(out, wdl, qr, sg, pg, pv, pl, hp, ag, av, aug.arange12, lv, lq, args.pol_weight)
                    r.scaler.scale(loss).backward()
                    r.scaler.unscale_(r.opt)
                    torch.nn.utils.clip_grad_norm_(r.model.parameters(), 2.0)
                    r.scaler.step(r.opt)
                    r.scaler.update()
                    r.tr_loss_sum += float(loss.item())
                    r.steps += 1
            del gc_tr, perm
            if device.type == "cuda":
                torch.cuda.empty_cache()

        if single_train is not None:
            train_gpu_chunk(single_train[0], single_train[1])
        else:
            order = list(range(len(train_files)))
            rng.shuffle(order)
            fut = chunk_io_pool.submit(load_chunk, train_files[order[0]])
            for idx_pos in range(len(order)):
                kind, arr = fut.result()
                if idx_pos + 1 < len(order):
                    fut = chunk_io_pool.submit(load_chunk, train_files[order[idx_pos + 1]])
                train_gpu_chunk(kind, arr)
                del arr
                gc.collect()

        for r in runners:
            r.sched.step()

        dev_res = eval_models_on_dev(runners, dev_cpu, args.batch, device, aug, lv, lq)
        peak_gb = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
        dt = time.time() - ep_t0
        for r in runners:
            agg = dev_res[r.name]
            score = agg["mse_q"] + 0.025 * agg["pol_ce"]
            mark = ""
            if score < r.best_dev:
                r.best_dev = score
                n_exp = r.model.export_pgv2(r.out_path)
                q_bytes = r.model.export_pgv2q(r.out_path.with_suffix(".pgv2q"))
                torch.save({"cfg": r.cfg.__dict__, "state": r.model.state_dict()}, r.out_path.with_suffix(".pt"))
                mark = f" *saved({n_exp}p, {q_bytes}B q8)"
            print(
                f"ep {ep:2d}/{args.epochs} [{r.name}] ({dt:.1f}s, vram={peak_gb:.2f}GB) "
                f"tr={r.tr_loss_sum/max(1,r.steps):.4f} | dev: qMSE={agg['mse_q']:.5f} zMSE={agg['mse_z']:.4f} "
                f"polCE={agg['pol_ce']:.4f} top1={agg['top1']*100:.1f}% plan={agg['plan']:.4f}{mark}",
                flush=True,
            )

    chunk_io_pool.shutdown(wait=True)


if __name__ == "__main__":
    main()
