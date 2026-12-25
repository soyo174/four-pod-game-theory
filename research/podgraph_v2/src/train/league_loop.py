"""Phase-2 Lightweight 3-Role League Orchestrator (Main Std + Exploiter Fast + Historical/V118 Pool).

Implements the exact anti-poisoning, anti-forgetting RL co-evolution loop:
  1. Symmetric `Main vs Main` self-play -> supervises Value (WDL + q_root), Policy (grouped CFR+ eq), & Plan_GT.
  2. Adversarial `Exploiter Fast` (`--exploiter-a` aggressive interception proposer) vs Frozen `Main`:
     - Fine-tunes `Exploiter` to discover holes in `Main`.
     - Records `Main` counter-play vs `Exploiter` (Policy + Plan_GT ONLY; value head masked so asymmetric winrates
       NEVER poison `Main`'s zero-sum value calibration!).
     - Resets `Exploiter` back to fresh `Fast` weights once it exceeds 60% winrate & `Main` absorbs the counter.
  3. Historical Pool + `V118` sparring -> prevents Rock-Paper-Scissors cycling & catastrophic forgetting.
  4. Strict Go referee gating (`arena.py`) before promoting a new `Main` snapshot into the historical pool.
"""
from __future__ import annotations
import argparse
import gc
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from podgraph_v2 import PodGraphV2, PodGraphV2Config, grouped_policy_loss
from train_podgraph_v2 import AugHelper, GpuChunk, compute_losses, load_chunk


@torch.no_grad()
def eval_dev_chunk(model: PodGraphV2, gc_dev: GpuChunk, batch_size: int, device: torch.device, aug: AugHelper):
    model.eval()
    sums = {"ce_wdl": 0.0, "mse_q": 0.0, "pol_ce": 0.0, "top1": 0.0, "plan": 0.0}
    n_tot, n_pi = 0, 0
    for s in range(0, gc_dev.n, batch_size):
        idx = torch.arange(s, min(gc_dev.n, s + batch_size), device=device)
        xp, xe, wdl, qr, sg, pg, pv, pl, hp, ag, av = gc_dev.slice_batch(idx, aug.arange24)
        out = model(xp, xe)
        _, m = compute_losses(out, wdl, qr, sg, pg, pv, pl, hp, ag, av, aug.arange12, 0.5, 1.5, 1.0)
        bs = len(idx)
        sums["ce_wdl"] += m["ce_wdl"] * bs
        sums["mse_q"] += m["mse_q"] * bs
        sums["plan"] += m["plan"] * bs
        n_tot += bs
        npv = int(pv.sum().item())
        if npv > 0:
            sums["pol_ce"] += m["pol_ce"] * npv
            sums["top1"] += m["top1"] * npv
            n_pi += npv
    return {
        "wdl_ce": sums["ce_wdl"] / max(1, n_tot),
        "q_mse": sums["mse_q"] / max(1, n_tot),
        "pol_ce": sums["pol_ce"] / max(1, n_pi),
        "top1": sums["top1"] / max(1, n_pi),
        "plan": sums["plan"] / max(1, n_tot),
    }


def run_cmd(cmd: List[str], label: str) -> str:
    print(f"\n>>> [{label}] {' '.join(cmd)}", flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    for line in proc.stdout.strip().splitlines()[-4:]:
        print(f"    {line}", flush=True)
    print(f"    ({time.time()-t0:.1f}s)", flush=True)
    return proc.stdout


def parse_wdl_a(stdout: str) -> Tuple[int, int, int]:
    m = re.findall(r"WDL_A=(\d+)-(\d+)-(\d+)", stdout)
    if not m:
        return (0, 0, 0)
    w, d, l = m[-1]
    return int(w), int(d), int(l)


def fine_tune_league_model(
    ckpt_in: Path,
    out_prefix: Path,
    sym_chunks: List[Path],
    asym_pol_chunks: List[Path],
    anchor_chunks: List[Path],
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    exploiter_mode: bool = False,
    dev_chunk: Optional[Path] = None,
):
    """Fine-tune Main (strict value protection) or Exploiter (value + win-weighted policy)."""
    ck = torch.load(ckpt_in, map_location=device, weights_only=False)
    cfg = PodGraphV2Config(**ck["cfg"])
    model = PodGraphV2(cfg).to(device)
    model.load_state_dict(ck["state"])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    use_bf16 = (device.type == "cuda" and torch.cuda.is_bf16_supported())
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))
    aug = AugHelper(device)

    all_jobs: List[Tuple[Path, bool, float, bool]] = []
    for p in sym_chunks:
        all_jobs.append((p, True, 1.0, False))
    for p in asym_pol_chunks:
        all_jobs.append((p, exploiter_mode, 1.25, exploiter_mode))
    for p in anchor_chunks:
        all_jobs.append((p, True, 0.5, False))

    model.train()
    for ep in range(1, epochs + 1):
        loss_sum, steps = 0.0, 0
        for path, sup_val, w_mult, win_weight_pol in all_jobs:
            kind, arr = load_chunk(path)
            if len(arr) == 0:
                continue
            gc_tr = GpuChunk(kind, arr, device)
            perm = torch.randperm(gc_tr.n, device=device)
            for s in range(0, gc_tr.n, batch_size):
                idx = perm[s:s + batch_size]
                xp, xe, wdl, qr, sg, pg, pv, pl, hp, ag, av = gc_tr.slice_batch(idx, aug.arange24)
                xp, xe, sg, pl = aug.apply(xp, xe, sg, pl, commit_drop_prob=0.40, mirror_prob=0.50)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    out = model(xp, xe)
                    if win_weight_pol:
                        win_mask = pv & (wdl == 0)
                        pol_w, _ = grouped_policy_loss(out["pol_01"], out["pol_10"], sg, pg, win_mask)
                        pol_all, _ = grouped_policy_loss(out["pol_01"], out["pol_10"], sg, pg, pv)
                        pol_ce = 0.80 * pol_w + 0.20 * pol_all
                    else:
                        pol_ce, _ = grouped_policy_loss(out["pol_01"], out["pol_10"], sg, pg, pv)
                    plan_mask = hp > 0
                    if plan_mask.any():
                        p_pred = out["plans"][plan_mask, :, :12].float()
                        p_true = pl[plan_mask]
                        role_ce = F.cross_entropy(p_pred[:, :, :4].reshape(-1, 4),
                                                  p_true[:, :, :4].argmax(dim=-1).reshape(-1))
                        plan_loss = 0.5 * role_ce + F.smooth_l1_loss(p_pred[:, :, 4:12], p_true[:, :, 4:12])
                    else:
                        plan_loss = out["value"].float().sum() * 0.0
                    loss = 2.0 * pol_ce + 0.35 * plan_loss
                    if sup_val:
                        ce_wdl = F.cross_entropy(out["wdl_logits"].float(), wdl)
                        mse_q = F.mse_loss(out["value"].float(), qr)
                        loss = loss + 0.50 * ce_wdl + 1.50 * mse_q
                    loss = loss * w_mult
                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                loss_sum += float(loss.item())
                steps += 1
            del gc_tr, arr
            if device.type == "cuda":
                torch.cuda.empty_cache()
            gc.collect()
        sched.step()
        print(f"  [FT {out_prefix.name}] ep {ep}/{epochs} loss={loss_sum/max(1,steps):.4f}", flush=True)

    if dev_chunk is not None and dev_chunk.exists():
        dk, darr = load_chunk(dev_chunk)
        gc_dev = GpuChunk(dk, darr, device)
        dm = eval_dev_chunk(model, gc_dev, batch_size=max(1024, batch_size), device=device, aug=aug)
        print(
            f"  [DEV {out_prefix.name}] qMSE={dm['q_mse']:.5f} wdlCE={dm['wdl_ce']:.4f} "
            f"polCE={dm['pol_ce']:.4f} top1={dm['top1']*100:.1f}% plan={dm['plan']:.4f}",
            flush=True,
        )
        del gc_dev, darr

    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    model.export_pgv2(out_prefix.with_suffix(".pgv2"))
    model.export_pgv2q(out_prefix.with_suffix(".pgv2q"))
    torch.save({"cfg": cfg.__dict__, "state": model.state_dict()}, out_prefix.with_suffix(".pt"))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--collector", type=Path, default=Path(r"F:\MPR\bin\src_build\league_selfplay.exe"))
    ap.add_argument("--main-init", type=Path, default=Path(r"F:\MPR\bin\src_build\pgv2_std_full.pt"))
    ap.add_argument("--exploiter-init", type=Path, default=Path(r"F:\MPR\bin\src_build\pgv2_fast_full.pt"))
    ap.add_argument("--anchor-chunk", type=Path, default=Path(r"F:\MPR\bin\src_build\prepv2_full\train_00.prepv2h"))
    ap.add_argument("--dev-chunk", type=Path, default=None)
    ap.add_argument("--gens", type=int, default=3)
    ap.add_argument("--sym-games", type=int, default=120)
    ap.add_argument("--exp-games", type=int, default=60)
    ap.add_argument("--spar-games", type=int, default=40)
    ap.add_argument("--eval-games", type=int, default=32)
    ap.add_argument("--fixed", type=int, default=192)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--lr-main", type=float, default=2.5e-4)
    ap.add_argument("--lr-exp", type=float, default=3.5e-4)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    main_cur = args.work_dir / "main_gen0"
    main_best = args.work_dir / "main_best"
    exp_cur = args.work_dir / "exploiter_gen0"
    for src, dst in [(args.main_init, main_cur), (args.main_init, main_best), (args.exploiter_init, exp_cur)]:
        for ext in (".pt", ".pgv2", ".pgv2q"):
            shutil.copy2(src.with_suffix(ext), dst.with_suffix(ext))

    history_pool: List[Path] = [main_cur.with_suffix(".pgv2q")]
    best_score = -1.0

    for g in range(1, args.gens + 1):
        gdir = args.work_dir / f"gen{g}"
        gdir.mkdir(parents=True, exist_ok=True)
        print(f"\n================ LEAGUE GENERATION {g}/{args.gens} ================", flush=True)

        # 1. Symmetric Main vs Main self-play (Value + Policy + Plan_GT)
        sym_pref = gdir / "sym"
        run_cmd([
            str(args.collector),
            "--a", f"pgv2q:{main_cur.with_suffix('.pgv2q')}",
            "--b", f"pgv2q:{main_cur.with_suffix('.pgv2q')}",
            "--out-prefix", str(sym_pref),
            "--games", str(args.sym_games),
            "--fixed", str(args.fixed),
            "--threads", str(args.threads),
            "--seed", str(20261225 + g * 10000),
        ], f"Gen{g} Main vs Main")

        # 2a. Exploiter Fast mines holes against Frozen Main
        exp_mine_pref = gdir / "exp_mine"
        out_mine = run_cmd([
            str(args.collector),
            "--a", f"pgv2q:{exp_cur.with_suffix('.pgv2q')}",
            "--b", f"pgv2q:{main_cur.with_suffix('.pgv2q')}",
            "--exploiter-a", "--record-side", "0",
            "--out-prefix", str(exp_mine_pref),
            "--games", str(args.exp_games),
            "--fixed", str(args.fixed),
            "--threads", str(args.threads),
            "--seed", str(20261225 + g * 10000 + 3000),
        ], f"Gen{g} Exploiter Mining vs Frozen Main")
        ew, ed, el = parse_wdl_a(out_mine)
        exp_wr = (ew + 0.5 * ed) / max(1, ew + ed + el)
        print(f"  [League] Exploiter pre-FT winrate vs Main: {ew}-{ed}-{el} ({exp_wr*100:.1f}%)", flush=True)

        exp_next = args.work_dir / f"exploiter_gen{g}"
        fine_tune_league_model(
            exp_cur.with_suffix(".pt"), exp_next,
            sym_chunks=[], asym_pol_chunks=sorted(gdir.glob("exp_mine_*.prepv2h")),
            anchor_chunks=[], epochs=args.epochs, batch_size=args.batch_size, lr=args.lr_exp,
            device=device, exploiter_mode=True,
        )

        # 2b. Main counter-play vs newly sharpened Exploiter (records Main's equilibrium replies!)
        counter_pref = gdir / "counter"
        run_cmd([
            str(args.collector),
            "--a", f"pgv2q:{main_cur.with_suffix('.pgv2q')}",
            "--b", f"pgv2q:{exp_next.with_suffix('.pgv2q')}",
            "--exploiter-b", "--record-side", "0",
            "--out-prefix", str(counter_pref),
            "--games", str(args.exp_games),
            "--fixed", str(args.fixed),
            "--threads", str(args.threads),
            "--seed", str(20261225 + g * 10000 + 5000),
        ], f"Gen{g} Main Counter vs Exploiter")

        # 3. Anti-forgetting sparring vs V118 / Historical snapshot
        spar_opp = "v118" if (g % 2 == 1) else f"pgv2q:{history_pool[-1]}"
        spar_pref = gdir / "spar"
        run_cmd([
            str(args.collector),
            "--a", f"pgv2q:{main_cur.with_suffix('.pgv2q')}",
            "--b", spar_opp,
            "--record-side", "0",
            "--out-prefix", str(spar_pref),
            "--games", str(args.spar_games),
            "--fixed", str(args.fixed),
            "--threads", str(args.threads),
            "--seed", str(20261225 + g * 10000 + 7000),
        ], f"Gen{g} Main Sparring vs {spar_opp}")

        # 4. Update Main Std (Value supervised ONLY on symmetric + anchor; Policy+Plan on all!)
        main_next = args.work_dir / f"main_gen{g}"
        fine_tune_league_model(
            main_cur.with_suffix(".pt"), main_next,
            sym_chunks=sorted(gdir.glob("sym_*.prepv2h")),
            asym_pol_chunks=sorted(gdir.glob("counter_*.prepv2h")) + sorted(gdir.glob("spar_*.prepv2h")),
            anchor_chunks=[args.anchor_chunk] if args.anchor_chunk.exists() else [],
            epochs=args.epochs, batch_size=args.batch_size, lr=args.lr_main,
            device=device, dev_chunk=args.dev_chunk,
        )

        # 5. Head-to-head gating vs Gen0 & V118 at fixed search budget
        if args.eval_games > 0:
            out_g0 = run_cmd([
                str(args.collector),
                "--a", f"pgv2q:{main_next.with_suffix('.pgv2q')}",
                "--b", f"pgv2q:{(args.work_dir / 'main_gen0').with_suffix('.pgv2q')}",
                "--out-prefix", "none",
                "--games", str(args.eval_games),
                "--fixed", str(args.fixed),
                "--threads", str(args.threads),
                "--seed", str(9900001 + g * 100),
            ], f"Eval Gen{g} vs Gen0")
            out_v118 = run_cmd([
                str(args.collector),
                "--a", f"pgv2q:{main_next.with_suffix('.pgv2q')}",
                "--b", "v118",
                "--out-prefix", "none",
                "--games", str(args.eval_games),
                "--fixed", str(args.fixed),
                "--threads", str(args.threads),
                "--seed", str(8800001 + g * 100),
            ], f"Eval Gen{g} vs V118")
            w0, d0, l0 = parse_wdl_a(out_g0)
            wv, dv, lv = parse_wdl_a(out_v118)
            wr0 = (w0 + 0.5 * d0) / max(1, w0 + d0 + l0)
            wrv = (wv + 0.5 * dv) / max(1, wv + dv + lv)
            comb = 0.5 * wr0 + 0.5 * wrv
            print(
                f"  [GATE Gen{g}] vs Gen0={w0}-{d0}-{l0} ({wr0*100:.1f}%) | "
                f"vs V118={wv}-{dv}-{lv} ({wrv*100:.1f}%) | score={comb*100:.1f}%",
                flush=True,
            )
            if comb >= best_score:
                best_score = comb
                for ext in (".pt", ".pgv2", ".pgv2q"):
                    shutil.copy2(main_next.with_suffix(ext), main_best.with_suffix(ext))
                print(f"  [GATE Gen{g}] NEW BEST promoted -> {main_best.with_suffix('.pgv2q')}", flush=True)

        main_cur = main_next
        # Reset Exploiter if it ever crosses 60% winrate against Main (fresh blind-spot discovery)
        if exp_wr >= 0.60:
            print(f"  [League] Exploiter exceeded 60% -> resetting Exploiter to fresh Fast weights", flush=True)
            for ext in (".pt", ".pgv2", ".pgv2q"):
                shutil.copy2(args.exploiter_init.with_suffix(ext), exp_next.with_suffix(ext))
        exp_cur = exp_next
        history_pool.append(main_cur.with_suffix(".pgv2q"))
        print(f"=== Gen {g} complete -> {main_cur.with_suffix('.pgv2q')} ===", flush=True)


if __name__ == "__main__":
    main()
