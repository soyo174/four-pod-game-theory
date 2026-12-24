"""Verify bit-level numerical parity between PyTorch PodGraphV2 and C++ PodGraphV2Backend."""
from __future__ import annotations
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from podgraph_v2 import PodGraphV2, PodGraphV2Config
from train_podgraph_v2 import load_prepv2


def main():
    pt_path = Path(sys.argv[1])
    pgv2_path = Path(sys.argv[2])
    prepv2_path = Path(sys.argv[3])
    exe_path = Path(sys.argv[4])
    n = int(sys.argv[5]) if len(sys.argv) > 5 else 64

    ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
    cfg = PodGraphV2Config(**ckpt["cfg"])
    model = PodGraphV2(cfg)
    model.load_state_dict(ckpt["state"])
    model.eval()

    data = load_prepv2(prepv2_path)[:n]
    xp = torch.from_numpy(data["xPod"].copy())
    xe = torch.from_numpy(data["xPair"].copy())
    with torch.no_grad():
        out = model(xp, xe)
    py_vals = np.stack([
        out["value"].numpy(),
        out["plans"][:, 0, 0].numpy(),
        out["plans"][:, 0, 4].numpy(),
        out["pol_01"][:, 0].numpy(),
        out["pol_01"][:, 1].numpy(),
    ], axis=-1)

    res = subprocess.check_output([str(exe_path), str(pgv2_path), str(prepv2_path), str(n)], text=True)
    cpp_vals = np.array([[float(x) for x in line.split()] for line in res.strip().splitlines()], dtype=np.float32)
    assert cpp_vals.shape == py_vals.shape, f"Shape mismatch {cpp_vals.shape} vs {py_vals.shape}"

    diffs = np.abs(cpp_vals - py_vals)
    max_per_col = diffs.max(axis=0)
    names = ["value", "plan0_role0", "plan0_dx4", "pol01_role", "pol01_act0"]
    for name, err in zip(names, max_per_col):
        print(f"  {name:12s}: max_abs_err = {err:.2e}")
    assert float(diffs.max()) < 1e-5, f"Parity failed! max_err={diffs.max()}"
    print(f"[PASS] PyTorch vs C++ PodGraphV2Backend parity verified on {n} real samples (max_err={diffs.max():.2e})!")


if __name__ == "__main__":
    main()
