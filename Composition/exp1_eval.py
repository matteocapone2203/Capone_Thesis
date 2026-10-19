"""
TimeGAN and TimeVAE on the four NASA classes under the evaluation protocol of
the comparison architectures (GAN, WGAN-GP, VAE).

The generators are trained beforehand by the original scripts with their
default settings and --out-dir pointing to exp1_timeseries; this script only
loads the weights. For a class with N real windows, n = min(N, 400) synthetic
windows are compared with n real ones, over six seeds that change both the
generation noise and the real subset; the real-vs-real floor is computed for
classes with at least 250 windows. The sampling and the metric rows are those
of EvaluateComparisonModels.py, imported by path.

Writes results/exp1_timeseries.json.
"""
import importlib.util
import json
import os
import sys

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
SCRIPTS = os.path.join(REPO_ROOT, "Scripts")
CKPT = os.path.join(HERE, "exp1_timeseries")
sys.path.insert(0, os.path.join(SCRIPTS, "Utils"))
sys.path.insert(0, os.path.join(SCRIPTS, "Diffusion"))

import common_utils as cu


def load_module(name, path):
    """Import a script by path under a unique module name."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


ecm = load_module("ecm", os.path.join(SCRIPTS, "Diffusion", "EvaluateComparisonModels.py"))
tgan = load_module("timegan_poc", os.path.join(SCRIPTS, "GAN", "TimeGAN_ProofOfConcept.py"))
tvae = load_module("timevae_poc", os.path.join(SCRIPTS, "VAE", "TimeVAE_ProofOfConcept.py"))

SEEDS = tuple(range(6))


def timegan_sampler(model, device):
    """Sampling of the TimeGAN script: uniform noise through generator, supervisor and recovery, clipped to [0, 1]."""
    def sample(n, seed):
        torch.manual_seed(seed)
        with torch.no_grad():
            z = torch.rand(n, ecm.WINDOW_LENGTH, model.z_dim, device=device)
            x = model.recovery(model.supervisor(model.generator(z)))
        return x.squeeze(-1).cpu().numpy().clip(0, 1)
    return sample


def main():
    device = cu.get_device(False)
    real = {c: cu.load_fault_windows("NASA", c, None) for c in ecm.CLASSES}
    print("Real windows:", {c: len(v) for c, v in real.items()}, flush=True)
    res = {"seeds": list(SEEDS), "architectures": {"TimeGAN": {}, "TimeVAE": {}}, "floor": {}}
    out = os.path.join(HERE, "results", "exp1_timeseries.json")
    for cname in ecm.CLASSES:
        g = tgan.TimeGAN(feature_dim=1, hidden_dim=24, num_layers=3).to(device)
        g.load_state_dict(torch.load(os.path.join(CKPT, f"TimeGAN_Model_{cname}.pth"),
                                     map_location=device, weights_only=True))
        g.eval()
        v = tvae.TimeVAE(seq_length=ecm.WINDOW_LENGTH, latent_dim=16, decoder_type="interpretable",
                         trend_poly=2, num_seasons=10).to(device)
        v.load_state_dict(torch.load(os.path.join(CKPT, f"TimeVAE_Model_{cname}.pth"),
                                     map_location=device, weights_only=True))
        v.eval()
        samplers = {"TimeGAN": timegan_sampler(g, device),
                    "TimeVAE": ecm.latent_sampler(v.decode, 16, device)}
        for arch, sample in samplers.items():
            r = ecm.evaluate(real[cname], sample, SEEDS)
            res["architectures"][arch][cname] = r
            m = np.nanmean(np.array(r["rows"], dtype=float), axis=0)
            print(f"{arch} / {cname}: FD {m[0]:.4f} ACF {m[1]:.4f} Disc {m[2]:.3f} TSTR {m[3]:.4f}", flush=True)
        res["floor"][cname] = ecm.floor(real[cname], SEEDS)
        with open(out, "w") as f:
            json.dump(res, f)
    print("Finished.")


if __name__ == "__main__":
    main()
