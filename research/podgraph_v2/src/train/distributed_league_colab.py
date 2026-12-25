"""Distributed Multi-VM Colab Phase-2 3-Role League RL Coordinator.

Fans out CPU-heavy multi-threaded C++ AVX2 self-play across ALL active Colab VMs
(1 GPU High-RAM VM + N CPU High-RAM VMs) in parallel, transfers compact gzip-1 shards
to the GPU VM, updates Main (Std 96/32/2), Exploiter (Fast 64/32/2), AND a co-evolved
Fast student (for <100k UTF-16 CodinGame submission), runs distributed head-to-head
gating against Gen0 and V118, saves every generation locally, and optionally stops
all VMs automatically on exit.
"""
from __future__ import annotations
import argparse
import concurrent.futures
import gzip
import os
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_COLAB_LOCK_STAGGER = threading.Lock()
_GPU_UPLOAD_LOCK = threading.Lock()


def run_colab(args: List[str], label: str = "", retries: int = 2, proc_timeout: int = 900) -> str:
    last_err = ""
    for attempt in range(retries + 1):
        try:
            r = subprocess.run(["colab"] + args, capture_output=True, text=True, timeout=proc_timeout)
            if r.returncode == 0:
                return r.stdout
            last_err = f"[{label or 'colab'}] failed (rc={r.returncode}):\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}"
        except subprocess.TimeoutExpired:
            last_err = f"[{label or 'colab'}] timed out after {proc_timeout}s"
        if attempt < retries:
            print(f"    [RETRY {attempt+1}/{retries}] {label}: {last_err.splitlines()[0]}", flush=True)
            time.sleep(3.0 * (attempt + 1))
    raise RuntimeError(last_err)


def upload_chunked(vm: str, local_path: Path, remote_path: str, chunk_mb: int = 16):
    """Upload safely through Colab's Jupyter Contents API by splitting files > chunk_mb."""
    size = local_path.stat().st_size
    chunk_bytes = chunk_mb * 1024 * 1024
    if size <= chunk_bytes:
        run_colab(["upload", "-s", vm, str(local_path), remote_path], f"ul:{vm}:{local_path.name}")
        return
    parts_dir = local_path.parent / f"_parts_{local_path.stem}"
    parts_dir.mkdir(parents=True, exist_ok=True)
    remote_parts = []
    try:
        with open(local_path, "rb") as fin:
            idx = 0
            while True:
                buf = fin.read(chunk_bytes)
                if not buf:
                    break
                p_loc = parts_dir / f"p{idx:03d}.bin"
                p_loc.write_bytes(buf)
                p_rem = f"{remote_path}.p{idx:03d}"
                run_colab(["upload", "-s", vm, str(p_loc), p_rem], f"ul:{vm}:{local_path.name}:p{idx}")
                remote_parts.append(p_rem)
                p_loc.unlink(missing_ok=True)
                idx += 1
        join_code = (
            f"from pathlib import Path\n"
            f"parts = {remote_parts!r}\n"
            f"out = Path({remote_path!r})\n"
            f"out.parent.mkdir(parents=True, exist_ok=True)\n"
            f"with open(out, 'wb') as f:\n"
            f"    for p in parts:\n"
            f"        pp = Path(p); f.write(pp.read_bytes()); pp.unlink()\n"
            f"print('JOINED', out, out.stat().st_size)\n"
        )
        r = subprocess.run(["colab", "exec", "-s", vm, "--timeout", "120"], input=join_code, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"join on {vm} failed: {r.stdout} {r.stderr}")
    finally:
        shutil.rmtree(parts_dir, ignore_errors=True)


def probe_vm_cpus(vms: List[str]) -> Dict[str, int]:
    code = "import os; print('NPROC=' + str(os.cpu_count()))"
    def one(vm: str) -> Tuple[str, int]:
        r = subprocess.run(
            ["colab", "exec", "-s", vm, "--timeout", "60"],
            input=code, capture_output=True, text=True,
        )
        if r.returncode != 0:
            raise RuntimeError(f"probe {vm} failed: {r.stdout} {r.stderr}")
        m = re.search(r"NPROC=(\d+)", r.stdout)
        return vm, int(m.group(1)) if m else 4
    out: Dict[str, int] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(vms)) as ex:
        for vm, n in ex.map(one, vms):
            out[vm] = n
    return out


def allocate_games(total_games: int, vm_cpus: Dict[str, int], vms: List[str]) -> Dict[str, int]:
    """Split games proportionally by vCPU count, keeping each shard even for seat-alternation fairness."""
    tot_c = sum(vm_cpus[v] for v in vms)
    alloc = {}
    rem = total_games
    for i, v in enumerate(vms):
        if i == len(vms) - 1:
            g = max(2, rem)
        else:
            raw = int(round(total_games * (vm_cpus[v] / tot_c)))
            g = max(2, (raw // 2) * 2)
            rem -= g
        alloc[v] = g
    return alloc


def parse_wdl(text: str) -> Tuple[int, int, int]:
    m = re.findall(r"WDL_A=(\d+)-(\d+)-(\d+)", text)
    if not m:
        return (0, 0, 0)
    w, d, l = m[-1]
    return int(w), int(d), int(l)


def parse_samples(text: str) -> Tuple[int, int]:
    m = re.findall(r"samples=(\d+)\s+piValid=(\d+)", text)
    if not m:
        return (0, 0)
    s, p = m[-1]
    return int(s), int(p)


def sync_file_to_workers(local_path: Path, remote_path: str, workers: List[str]):
    if not workers:
        return
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(workers)) as ex:
        futs = [
            ex.submit(run_colab, ["upload", "-s", vm, str(local_path), remote_path], f"upload->{vm}")
            for vm in workers
        ]
        for f in futs:
            f.result()


def run_distributed_collect(
    vms: List[str],
    gpu_vm: str,
    vm_cpus: Dict[str, int],
    collect_script: Path,
    a_spec: str,
    b_spec: str,
    remote_gen_dir: str,
    tag: str,
    total_games: int,
    fixed: int,
    base_seed: int,
    extra_flags: str,
    local_tmp: Path,
    eval_only: bool = False,
    local_collector: Optional[Path] = None,
    local_threads: int = 0,
    local_a_spec: Optional[str] = None,
    local_b_spec: Optional[str] = None,
) -> Tuple[int, int, int, int, int]:
    all_nodes = list(vms)
    weights = dict(vm_cpus)
    if local_collector is not None and local_threads > 0:
        all_nodes.append("__local__")
        # Local 4.0 GHz i5-12400F per-thread speed is ~1.5x cloud 2.0 GHz vCPU
        weights["__local__"] = int(round(local_threads * 1.5))
    alloc = allocate_games(total_games, weights, all_nodes)
    t0 = time.time()

    def worker(idx_vm: Tuple[int, str]):
        idx, vm = idx_vm
        g_n = alloc[vm]
        if vm == "__local__":
            assert local_collector is not None
            local_tmp.mkdir(parents=True, exist_ok=True)
            out_base = "none" if eval_only else str(local_tmp / f"{tag}_w{idx}")
            if out_base != "none":
                for old in local_tmp.glob(f"{tag}_w{idx}_*.prepv2h*"):
                    old.unlink(missing_ok=True)
            extra = [x for x in extra_flags.split() if x]
            cmd = [
                str(local_collector),
                "--a", local_a_spec or a_spec,
                "--b", local_b_spec or b_spec,
                "--out-prefix", out_base,
                "--games", str(g_n),
                "--fixed", str(fixed),
                "--threads", str(local_threads),
                "--seed", str(base_seed + idx * 100000),
            ] + extra
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError(f"[local:{tag}] failed:\n{r.stdout}\n{r.stderr}")
            w, d, l = parse_wdl(r.stdout)
            s, p = parse_samples(r.stdout)
            gz_files = []
            if out_base != "none":
                for ch in sorted(local_tmp.glob(f"{tag}_w{idx}_*.prepv2h")):
                    gz = Path(str(ch) + ".gz")
                    with open(ch, "rb") as fin, gzip.open(gz, "wb", compresslevel=1) as fout:
                        shutil.copyfileobj(fin, fout, length=4 * 1024 * 1024)
                    ch.unlink(missing_ok=True)
                    gz_files.append(str(gz))
            print(f"    -> [{tag}:local] {g_n}g done in {time.time()-t0:.1f}s | WDL={w}-{d}-{l}", flush=True)
            return vm, idx, w, d, l, s, p, gz_files

        if vm != "__local__":
            time.sleep(idx * 1.5)  # Stagger colab CLI startups to avoid sessions.json lock contention
        t_w = time.time()
        out_base = "none" if eval_only else f"{remote_gen_dir}/{tag}_w{idx}"
        compress = "0" if (eval_only or vm == gpu_vm) else "1"
        cmd = [
            "exec", "-s", vm, "--timeout", "120", "-f", str(collect_script),
            "--env", f"A_SPEC={a_spec}",
            "--env", f"B_SPEC={b_spec}",
            "--env", f"OUT_BASE={out_base}",
            "--env", f"GAMES={g_n}",
            "--env", f"FIXED={fixed}",
            "--env", f"SEED={base_seed + idx * 100000}",
            "--env", f"EXTRA_FLAGS={extra_flags}",
            "--env", f"COMPRESS={compress}",
        ]
        out = run_colab(cmd, f"collect:{tag}:{vm}", retries=2, proc_timeout=900)
        w, d, l = parse_wdl(out)
        s, p = parse_samples(out)
        gz_files = re.findall(r"COMPRESSED_CHUNK=(\S+)", out)
        print(f"    -> [{tag}:{vm}] {g_n}g done in {time.time()-t_w:.1f}s | WDL={w}-{d}-{l}", flush=True)
        return vm, idx, w, d, l, s, p, gz_files

    tot_w = tot_d = tot_l = tot_s = tot_p = 0
    transfers: List[Tuple[str, str]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(all_nodes)) as ex:
        futs = [ex.submit(worker, (i, vm)) for i, vm in enumerate(all_nodes)]
        for f in concurrent.futures.as_completed(futs):
            vm, idx, w, d, l, s, p, gz_files = f.result()
            tot_w += w
            tot_d += d
            tot_l += l
            tot_s += s
            tot_p += p
            for rf in gz_files:
                transfers.append((vm, rf))

    dt_play = time.time() - t0
    if transfers:
        t_tr = time.time()
        local_tmp.mkdir(parents=True, exist_ok=True)
        def transfer_one(item: Tuple[str, str]):
            src_vm, path_str = item
            if src_vm == "__local__":
                loc = Path(path_str)
                with _GPU_UPLOAD_LOCK:
                    upload_chunked(gpu_vm, loc, f"{remote_gen_dir}/{loc.name}", chunk_mb=16)
                loc.unlink(missing_ok=True)
            else:
                fname = Path(path_str).name
                loc = local_tmp / fname
                run_colab(["download", "-s", src_vm, path_str, str(loc)], f"dl:{src_vm}:{fname}")
                with _GPU_UPLOAD_LOCK:
                    upload_chunked(gpu_vm, loc, f"{remote_gen_dir}/{fname}", chunk_mb=16)
                loc.unlink(missing_ok=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(transfers)) as ex:
            list(ex.map(transfer_one, transfers))
        dt_tr = time.time() - t_tr
        print(
            f"  [{tag}] {sum(alloc.values())}g across {alloc} | WDL_A={tot_w}-{tot_d}-{tot_l} "
            f"| samples={tot_s} piValid={tot_p} | play={dt_play:.1f}s sync={dt_tr:.1f}s",
            flush=True,
        )
    else:
        print(
            f"  [{tag}] {sum(alloc.values())}g across {alloc} | WDL_A={tot_w}-{tot_d}-{tot_l} "
            f"| samples={tot_s} piValid={tot_p} | play={dt_play:.1f}s",
            flush=True,
        )
    return tot_w, tot_d, tot_l, tot_s, tot_p


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gpu-vm", default="mpr-gpu")
    ap.add_argument("--cpu-vms", default="mpr-cpu1,mpr-cpu2")
    ap.add_argument("--pkg-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--gens", type=int, default=4)
    ap.add_argument("--sym-games", type=int, default=480)
    ap.add_argument("--exp-games", type=int, default=180)
    ap.add_argument("--spar-games", type=int, default=120)
    ap.add_argument("--eval-games", type=int, default=48)
    ap.add_argument("--fixed", type=int, default=192)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--lr-main", type=float, default=2.5e-4)
    ap.add_argument("--lr-exp", type=float, default=3.5e-4)
    ap.add_argument("--train-fast-student", action="store_true")
    ap.add_argument("--local-collector", type=Path, default=None)
    ap.add_argument("--local-threads", type=int, default=0)
    ap.add_argument("--local-init-dir", type=Path, default=Path("."))
    ap.add_argument("--stop-on-exit", action="store_true")
    args = ap.parse_args()

    cpu_vms = [x.strip() for x in args.cpu_vms.split(",") if x.strip()]
    all_vms = [args.gpu_vm] + cpu_vms
    collect_script = args.pkg_dir / "remote_collect.py"
    train_script = args.pkg_dir / "remote_train.py"
    local_tmp = args.out_dir / "_tmp_sync"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    try:
        vm_cpus = probe_vm_cpus(all_vms)
        print(f"=== CLUSTER READY: {vm_cpus} (total {sum(vm_cpus.values())} vCPUs) ===", flush=True)

        # Initialize /content/mpr/league on all VMs
        init_code = """
import shutil
from pathlib import Path
d = Path('/content/mpr/league')
d.mkdir(parents=True, exist_ok=True)
for src, dst in [('pgv2_std_full', 'main_gen0'), ('pgv2_std_full', 'main_best'),
                 ('pgv2_fast_full', 'exploiter_gen0'), ('pgv2_fast_full', 'fast_gen0')]:
    for ext in ('.pt', '.pgv2', '.pgv2q'):
        s = Path('/content/mpr/ckpt') / (src + ext)
        if s.exists():
            shutil.copy2(s, d / (dst + ext))
print('INIT_OK')
"""
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(all_vms)) as ex:
            def init_one(vm):
                r = subprocess.run(["colab", "exec", "-s", vm, "--timeout", "60"], input=init_code, capture_output=True, text=True)
                if r.returncode != 0:
                    raise RuntimeError(f"init {vm} failed: {r.stdout} {r.stderr}")
            list(ex.map(init_one, all_vms))

        main_cur = "/content/mpr/league/main_gen0"
        exp_cur = "/content/mpr/league/exploiter_gen0"
        fast_cur = "/content/mpr/league/fast_gen0"
        # Mirror gen0 locally so __local__ worker resolves pgv2q paths cleanly
        for src, dst in [("pgv2_std_full", "main_gen0"), ("pgv2_fast_full", "exploiter_gen0")]:
            s = args.local_init_dir / f"{src}.pgv2q"
            if s.exists():
                shutil.copy2(s, args.out_dir / f"{dst}.pgv2q")

        def to_local_spec(spec: str) -> str:
            if spec.startswith("pgv2q:/content/mpr/league/"):
                return "pgv2q:" + str(args.out_dir / Path(spec.split(":", 1)[1]).name)
            return spec

        loc_kw = dict(local_collector=args.local_collector, local_threads=args.local_threads)
        history_pool = [main_cur + ".pgv2q"]
        best_score = -1.0

        for g in range(1, args.gens + 1):
            t_gen = time.time()
            gdir = f"/content/mpr/league/gen{g}"
            print(f"\n================ DISTRIBUTED LEAGUE GEN {g}/{args.gens} ================", flush=True)

            # 1. Symmetric Main vs Main self-play across ALL VMs + Local
            a_s = f"pgv2q:{main_cur}.pgv2q"
            run_distributed_collect(
                all_vms, args.gpu_vm, vm_cpus, collect_script,
                a_s, a_s,
                gdir, "sym", args.sym_games, args.fixed,
                20261225 + g * 1000000, "", local_tmp,
                local_a_spec=to_local_spec(a_s), local_b_spec=to_local_spec(a_s), **loc_kw,
            )

            # 2a. Exploiter Fast mining vs Frozen Main across ALL VMs + Local
            ea_s, eb_s = f"pgv2q:{exp_cur}.pgv2q", f"pgv2q:{main_cur}.pgv2q"
            ew, ed, el, _, _ = run_distributed_collect(
                all_vms, args.gpu_vm, vm_cpus, collect_script,
                ea_s, eb_s,
                gdir, "exp_mine", args.exp_games, args.fixed,
                20261225 + g * 1000000 + 300000, "--exploiter-a --record-side 0", local_tmp,
                local_a_spec=to_local_spec(ea_s), local_b_spec=to_local_spec(eb_s), **loc_kw,
            )
            exp_wr = (ew + 0.5 * ed) / max(1, ew + ed + el)
            print(f"  [League] Exploiter pre-FT winrate vs Main: {ew}-{ed}-{el} ({exp_wr*100:.1f}%)", flush=True)

            # Train Exploiter on GPU VM & broadcast 88KB .pgv2q to CPU workers
            exp_next = f"/content/mpr/league/exploiter_gen{g}"
            out_tr_exp = run_colab([
                "exec", "-s", args.gpu_vm, "--timeout", "300", "-f", str(train_script),
                "--env", f"GEN_DIR={gdir}",
                "--env", f"CKPT_IN={exp_cur}.pt",
                "--env", f"OUT_PREFIX={exp_next}",
                "--env", "SYM_GLOB=",
                "--env", "ASYM_GLOB=exp_mine_*.prepv2h",
                "--env", "ANCHOR_FILE=",
                "--env", "DEV_FILE=",
                "--env", f"EPOCHS={args.epochs}",
                "--env", f"BATCH_SIZE={args.batch_size}",
                "--env", f"LR={args.lr_exp}",
                "--env", "EXPLOITER_MODE=1",
            ], f"train:exp:gen{g}")
            print(out_tr_exp.strip(), flush=True)

            loc_exp_q = args.out_dir / f"exploiter_gen{g}.pgv2q"
            run_colab(["download", "-s", args.gpu_vm, f"{exp_next}.pgv2q", str(loc_exp_q)], "dl:exp_q")
            sync_file_to_workers(loc_exp_q, f"{exp_next}.pgv2q", cpu_vms)

            # 2b. Main Counter vs newly sharpened Exploiter across ALL VMs + Local
            ca_s, cb_s = f"pgv2q:{main_cur}.pgv2q", f"pgv2q:{exp_next}.pgv2q"
            run_distributed_collect(
                all_vms, args.gpu_vm, vm_cpus, collect_script,
                ca_s, cb_s,
                gdir, "counter", args.exp_games, args.fixed,
                20261225 + g * 1000000 + 500000, "--exploiter-b --record-side 0", local_tmp,
                local_a_spec=to_local_spec(ca_s), local_b_spec=to_local_spec(cb_s), **loc_kw,
            )

            # 3. Anti-forgetting sparring vs V118 / Historical across ALL VMs + Local
            spar_opp = "v118" if (g % 2 == 1) else f"pgv2q:{history_pool[-1]}"
            sa_s = f"pgv2q:{main_cur}.pgv2q"
            run_distributed_collect(
                all_vms, args.gpu_vm, vm_cpus, collect_script,
                sa_s, spar_opp,
                gdir, "spar", args.spar_games, args.fixed,
                20261225 + g * 1000000 + 700000, "--record-side 0", local_tmp,
                local_a_spec=to_local_spec(sa_s), local_b_spec=to_local_spec(spar_opp), **loc_kw,
            )

            # 4. Update Main Std on GPU VM (Value protected on sym + anchor; Policy+Plan on all!)
            main_next = f"/content/mpr/league/main_gen{g}"
            out_tr_main = run_colab([
                "exec", "-s", args.gpu_vm, "--timeout", "300", "-f", str(train_script),
                "--env", f"GEN_DIR={gdir}",
                "--env", f"CKPT_IN={main_cur}.pt",
                "--env", f"OUT_PREFIX={main_next}",
                "--env", "SYM_GLOB=sym_*.prepv2h",
                "--env", "ASYM_GLOB=counter_*.prepv2h,spar_*.prepv2h",
                "--env", "ANCHOR_FILE=/content/mpr/anchor_200k.prepv2h",
                "--env", "DEV_FILE=/content/mpr/dev_100k.prepv2h",
                "--env", f"EPOCHS={args.epochs}",
                "--env", f"BATCH_SIZE={args.batch_size}",
                "--env", f"LR={args.lr_main}",
                "--env", "EXPLOITER_MODE=0",
            ], f"train:main:gen{g}")
            print(out_tr_main.strip(), flush=True)

            # Also co-train Fast (64/32/2) student on the same massive League dataset (for <100k CodinGame!)
            if args.train_fast_student:
                fast_next = f"/content/mpr/league/fast_gen{g}"
                out_tr_fast = run_colab([
                    "exec", "-s", args.gpu_vm, "--timeout", "300", "-f", str(train_script),
                    "--env", f"GEN_DIR={gdir}",
                    "--env", f"CKPT_IN={fast_cur}.pt",
                    "--env", f"OUT_PREFIX={fast_next}",
                    "--env", "SYM_GLOB=sym_*.prepv2h",
                    "--env", "ASYM_GLOB=counter_*.prepv2h,spar_*.prepv2h",
                    "--env", "ANCHOR_FILE=/content/mpr/anchor_200k.prepv2h",
                    "--env", "DEV_FILE=/content/mpr/dev_100k.prepv2h",
                    "--env", f"EPOCHS={args.epochs}",
                    "--env", f"BATCH_SIZE={args.batch_size}",
                    "--env", f"LR={args.lr_main}",
                    "--env", "EXPLOITER_MODE=0",
                ], f"train:fast:gen{g}")
                print(out_tr_fast.strip(), flush=True)
                for ext in (".pt", ".pgv2", ".pgv2q"):
                    run_colab(["download", "-s", args.gpu_vm, f"{fast_next}{ext}", str(args.out_dir / f"fast_gen{g}{ext}")], f"dl:fast{ext}")
                fast_cur = fast_next

            # Download Main gen checkpoint locally immediately & broadcast 172KB .pgv2q to CPU workers
            for ext in (".pt", ".pgv2", ".pgv2q"):
                run_colab(["download", "-s", args.gpu_vm, f"{main_next}{ext}", str(args.out_dir / f"main_gen{g}{ext}")], f"dl:main{ext}")
            sync_file_to_workers(args.out_dir / f"main_gen{g}.pgv2q", f"{main_next}.pgv2q", cpu_vms)

            # Clean raw chunks on GPU VM to keep disk lean
            subprocess.run(
                ["colab", "exec", "-s", args.gpu_vm, "--timeout", "60"],
                input=f"import shutil; shutil.rmtree('{gdir}', ignore_errors=True); print('CLEANED {gdir}')",
                capture_output=True, text=True,
            )

            # 5. Distributed Head-to-Head Gating across ALL VMs + Local!
            if args.eval_games > 0:
                mn_s = f"pgv2q:{main_next}.pgv2q"
                g0_s = "pgv2q:/content/mpr/league/main_gen0.pgv2q"
                w0, d0, l0, _, _ = run_distributed_collect(
                    all_vms, args.gpu_vm, vm_cpus, collect_script,
                    mn_s, g0_s,
                    gdir, "eval_gen0", args.eval_games, args.fixed,
                    9900001 + g * 1000, "", local_tmp, eval_only=True,
                    local_a_spec=to_local_spec(mn_s), local_b_spec=to_local_spec(g0_s), **loc_kw,
                )
                wv, dv, lv, _, _ = run_distributed_collect(
                    all_vms, args.gpu_vm, vm_cpus, collect_script,
                    mn_s, "v118",
                    gdir, "eval_v118", args.eval_games, args.fixed,
                    8800001 + g * 1000, "", local_tmp, eval_only=True,
                    local_a_spec=to_local_spec(mn_s), local_b_spec="v118", **loc_kw,
                )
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
                        shutil.copy2(args.out_dir / f"main_gen{g}{ext}", args.out_dir / f"main_best{ext}")
                    print(f"  [GATE Gen{g}] NEW BEST promoted -> {args.out_dir / 'main_best.pgv2q'}", flush=True)

            main_cur = main_next
            if exp_wr >= 0.60:
                print("  [League] Exploiter exceeded 60% -> resetting Exploiter to fresh Fast weights", flush=True)
                exp_cur = "/content/mpr/league/exploiter_gen0"
            else:
                exp_cur = exp_next
            history_pool.append(main_cur + ".pgv2q")
            print(f"=== GEN {g}/{args.gens} DONE in {(time.time()-t_gen)/60:.1f} min ===", flush=True)

        print(f"\nALL {args.gens} DISTRIBUTED GENERATIONS COMPLETE in {(time.time()-t_start)/60:.1f} min!", flush=True)
    finally:
        shutil.rmtree(local_tmp, ignore_errors=True)
        if args.stop_on_exit:
            print("\n[CLEANUP] Stopping all Colab sessions to save compute units...", flush=True)
            subprocess.run(["colab", "stop", "--all"], check=False)
            subprocess.run(["colab", "sessions"], check=False)


if __name__ == "__main__":
    main()
