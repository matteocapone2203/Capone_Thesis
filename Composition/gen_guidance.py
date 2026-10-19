"""Segments of the official checkpoint sampled at other guidance scales (checkpoint only read)."""
import os
import sys

import numpy as np
import torch

import bs_common as B
import ConditionalDiffusionUNet_Unified as U
from ConditionalDiffusionUNet_ProofOfConcept import ConditionalUNet1D, sample_ddim

args = U.build_arg_parser().parse_args([])
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
T = args.timesteps
beta = torch.linspace(0.0001, 0.02, T, device=device)
alpha_bar = torch.cumprod(1.0 - beta, dim=0)
ck = torch.load(os.path.join(B.REPO_ROOT, "Scripts", "Diffusion", "ConditionalDiffusionUNet_Unified.pth"), map_location=device,
                weights_only=False)
model = ConditionalUNet1D(num_classes=len(ck["class_names"]), base_ch=ck["base_ch"]).to(device)
model.load_state_dict(ck["state_dict"])
model.eval()
classes = sys.argv[1].split(",")
scales = [float(g) for g in sys.argv[2].split(",")]
seeds = [int(s) for s in sys.argv[3].split(",")]
n = int(sys.argv[4]) if len(sys.argv) > 4 else 400
for cname in classes:
    ci = ck["class_names"].index(cname)
    for gs in scales:
        for seed in seeds:
            path = os.path.join(B.HERE, "cache", "gpools", f"pool_{cname}_g{gs:g}_{seed}.npy")
            if os.path.exists(path):
                continue
            torch.manual_seed(seed)
            y = torch.full((n,), ci, dtype=torch.long, device=device)
            with torch.no_grad():
                x = sample_ddim(model, n, ck["seg_len"], y, alpha_bar, T, args.ddim_steps, model.null_class_idx, gs, device)
            np.save(path, (((x.cpu().numpy() + 1.0) / 2.0).clip(0, 1))[:, 0, :].astype(np.float32))
            print(cname, gs, seed, flush=True)
