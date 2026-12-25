"""Bulletproof Wave-Checkpointed v3 GPU Combat RL Runner.

Runs 4 waves x 150 iters (600 iters, ~920,000 full 3-lap combat games, ~36 min total),
downloading `best.pgc3` & `best.pt` locally after EVERY 9-minute wave so a Colab VM
disconnect can never lose more than 1 wave, and automatically stops Colab on exit!
"""
from __future__ import annotations
import argparse
import subprocess
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent
OUT = Path("out_rl_gpu_v3")
VM = "mpr-rl3"


def sh(cmd, check=True, input_text=None, timeout=900):
    r = subprocess.run(cmd, input=input_text, capture_output=True, text=True, timeout=timeout)
    if check and r.returncode != 0:
        raise RuntimeError(f"CMD failed ({r.returncode}): {cmd}\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}")
    return r


def ensure_vm_ready():
    s = sh(["colab", "sessions"], check=False).stdout
    if f"[{VM}]" in s:
        return
    print(f"[VM] Provisioning {VM} (T4)...", flush=True)
    r = sh(["colab", "new", "-s", VM, "--gpu", "T4"], check=False, timeout=90)
    if r.returncode != 0:
        sh(["colab", "new", "-s", VM, "--gpu", "T4", "--high-mem"], check=True, timeout=90)
    sh(["colab", "install", "-s", VM, "ninja"], check=True, timeout=180)
    sh(["colab", "exec", "-s", VM, "--timeout", "60"],
       input_text="from pathlib import Path; Path('/content/rl_gpu').mkdir(parents=True, exist_ok=True); print('DIR OK')")
    for fname in ("mpr_env_core.cuh", "mpr_env_core_v3.cuh", "mpr_cuda_ext_v3.cu", "train_ppo_v3.py"):
        sh(["colab", "upload", "-s", VM, str(SRC / fname), f"/content/rl_gpu/{fname}"])
    print(f"[VM] {VM} provisioned & uploaded OK!", flush=True)


def run_wave(wave_idx: int, iters: int, bc_iters: int, shape_s: float, shape_e: float, lr: float, init_local: Path | None):
    ensure_vm_ready()
    remote_init = ""
    if init_local is not None and init_local.exists():
        remote_init = f"/content/rl_gpu/init_w{wave_idx}.pt"
        sh(["colab", "upload", "-s", VM, str(init_local), remote_init])
    rdir = f"/content/rl_gpu/wave_{wave_idx}"
    args_list = [
        "/content/rl_gpu/train_ppo_v3.py",
        "--num-envs", "4096", "--rollout-steps", "64", "--iters", str(iters),
        "--ppo-epochs", "2", "--minibatch-size", "16384",
        "--bc-iters", str(bc_iters), "--co-exploiter", "--exp-intercept-bonus", "0.06",
        "--combat-frac", "0.20", "--pfsp-frac", "0.25",
        "--prestep-prob", "0.35", "--commit-drop-prob", "0.35",
        "--shape-start", str(shape_s), "--shape-end", str(shape_e), "--shape-zero-frac", "1.0",
        "--ent-coef", "0.0022", "--plan-coef", "0.25", "--lr", str(lr),
        "--eval-every", "50", "--seed", str(20261225 + wave_idx * 997),
        "--out-dir", rdir,
    ]
    if remote_init:
        args_list += ["--init-ckpt", remote_init]

    code = (
        "import subprocess, sys\n"
        f"cmd = [sys.executable, '-u'] + {args_list!r}\n"
        "p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)\n"
        "for line in p.stdout: print(line, end='', flush=True)\n"
        "raise SystemExit(p.wait())\n"
    )
    print(f"\n================ V3 WAVE {wave_idx}/4 (iters={iters} sh={shape_s}->{shape_e} lr={lr}) ================", flush=True)
    t0 = time.time()
    p = subprocess.Popen(
        ["colab", "exec", "-s", VM, "--timeout", "300"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    assert p.stdin is not None and p.stdout is not None
    p.stdin.write(code)
    p.stdin.close()
    for line in p.stdout:
        print(line, end="", flush=True)
    rc = p.wait()
    if rc != 0:
        raise RuntimeError(f"Wave {wave_idx} failed with rc={rc}")

    OUT.mkdir(parents=True, exist_ok=True)
    for stem in ("best", "latest"):
        for ext in (".pgc3", ".pt"):
            sh(["colab", "download", "-s", VM, f"{rdir}/{stem}{ext}", str(OUT / f"wave{wave_idx}_{stem}{ext}")])
    # Always mirror latest wave best to OUT/best.{pgc3,pt}
    for ext in (".pgc3", ".pt"):
        (OUT / f"best{ext}").write_bytes((OUT / f"wave{wave_idx}_best{ext}").read_bytes())
    print(f"=== WAVE {wave_idx} SYNCED LOCALLY in {(time.time()-t0)/60:.1f} min -> {OUT / 'best.pgc3'} ===", flush=True)
    return OUT / f"wave{wave_idx}_best.pt"


def main():
    global OUT, VM
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--vm", default=VM)
    args = ap.parse_args()
    OUT = args.out_dir
    VM = args.vm
    waves = [
        (1, 150, 30, 0.18, 0.08, 3.5e-4),
        (2, 150,  0, 0.08, 0.00, 2.8e-4),
        (3, 150,  0, 0.00, 0.00, 2.0e-4),
        (4, 150,  0, 0.00, 0.00, 1.2e-4),
    ]
    prev_pt: Path | None = None
    try:
        for w_idx, iters, bc, ss, se, lr in waves:
            for attempt in range(2):
                try:
                    prev_pt = run_wave(w_idx, iters, bc, ss, se, lr, prev_pt)
                    break
                except Exception as e:
                    print(f"[WARN] Wave {w_idx} attempt {attempt+1} error: {e}", flush=True)
                    if attempt == 1:
                        raise
                    time.sleep(5)
        print("\nALL 4 V3 WAVES COMPLETE (~920,000 COMBAT GAMES)!", flush=True)
    finally:
        print("\n[CLEANUP] Stopping all Colab sessions...", flush=True)
        subprocess.run(["colab", "stop", "--all"], check=False)
        subprocess.run(["colab", "sessions"], check=False)


if __name__ == "__main__":
    main()
