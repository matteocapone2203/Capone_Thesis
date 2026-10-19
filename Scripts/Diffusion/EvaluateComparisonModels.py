"""
Re-evaluation of the comparison models under the evaluation protocol of the
final model.

Two stages, each writing one JSON file to --out-dir:

  architectures  GAN, WGAN-GP and Convolutional VAE (one generator per NASA
                 class) against the real 250-sample windows, together with the
                 whole-window conditional diffusion model for reference.
  segments       Whole-window conditional diffusion model against the
                 segment-only diffusion model, compared at the segment level.
                 The anomalous interval of every generated window is extracted
                 with the detectors that produced the real training segments,
                 so that both models are measured against the same real
                 segments.

For a class with N real samples, n = min(N, 400) synthetic samples are
compared with n real ones; the real samples are never augmented. The
evaluation is repeated over --n-seeds seeds, which change both the generation
noise and the real subset. Each metric row is [Frechet distance, ACF MAD,
discriminative score, TSTR MAE, TRTR MAE]; the Frechet distance is NaN when
the covariance estimate is singular. The real-vs-real floor is computed only
for classes with at least 250 real samples.

With --resume, the segments stage skips the classes already stored in its JSON
file (same seeds and segment length), so that an interrupted run can be
completed class by class.

No model is retrained and no checkpoint is modified.
"""
import argparse
import contextlib
import importlib.util
import io
import json
import os
import sys
import time

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import torch

_DIFF_DIR = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS_DIR = os.path.dirname(_DIFF_DIR)
_ROOT_DIR = os.path.dirname(_SCRIPTS_DIR)
sys.path.insert(0, _DIFF_DIR)
sys.path.insert(0, os.path.join(_SCRIPTS_DIR, "Utils"))

import common_utils as cu
import common_utils_V3 as cu3
from ConditionalDiffusionUNet_ProofOfConcept import ConditionalUNet1D, sample_ddim

CLASSES = ["Bias", "Drifting", "Erratic_Behavior", "Spikes"]
# Upper bound on the number of samples per comparison (real and synthetic sides alike).
N_MAX = 400
# Window length and latent sizes the comparison generators were trained with.
WINDOW_LENGTH = 250
GAN_LATENT = 32
VAE_LATENT = 16


def load_module(name, path):
    """Import a script by path under a unique module name, since several scripts define a class called Generator."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def metrics(real, synth, seed):
    """Return [Frechet distance, ACF MAD, discriminative score, TSTR MAE, TRTR MAE] for one comparison."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        r = cu.evaluate_synthetic_quality(real, synth, label="x", seed=seed)
    fd = r["frechet_distance"] if r["frechet_distance"] is not None else float("nan")
    disc = r["discriminative_score"] if r["discriminative_score"] is not None else float("nan")
    tstr = r["tstr"] or {}
    return [fd, r["acf_mad"], disc, tstr.get("tstr_mae", float("nan")), tstr.get("trtr_mae", float("nan"))]


def dump(path, obj):
    """Write `obj` to `path` as JSON."""
    with open(path, "w") as f:
        json.dump(obj, f)


def load_partial(path, seeds, **fixed):
    """Return the results already stored in path if they were produced with the same seeds and settings, so that an interrupted stage can be resumed class by class."""
    if os.path.isfile(path):
        with open(path) as f:
            prev = json.load(f)
        if prev.get("seeds") == list(seeds) and all(prev.get(k) == v for k, v in fixed.items()):
            return prev
    return None


def evaluate(real, sample, seeds):
    """Metric rows of a generator against a real set, with n = min(N, 400) samples on both sides."""
    n = min(len(real), N_MAX)
    rows = []
    for seed in seeds:
        pick = np.random.default_rng(100 + seed).choice(len(real), n, replace=False)
        rows.append(metrics(real[pick], sample(n, seed), seed))
    return {"n": int(n), "n_real": int(len(real)), "rows": rows}


def floor(real, seeds):
    """Real-vs-real metric rows between two disjoint halves, or None if the class has fewer than 250 samples."""
    if len(real) < 250:
        return None
    half = min(N_MAX, len(real) // 2)
    rows = []
    for seed in seeds:
        perm = np.random.default_rng(300 + seed).permutation(len(real))
        rows.append(metrics(real[perm[:half]], real[perm[half:2 * half]], seed))
    return {"n": int(half), "n_real": int(len(real)), "rows": rows}


def latent_sampler(decode, latent_dim, device):
    """Wrap a decoder taking latent vectors into a sample(n, seed) function."""
    def sample(n, seed):
        torch.manual_seed(seed)
        with torch.no_grad():
            return decode(torch.randn(n, latent_dim, device=device)).cpu().numpy()
    return sample


class Diffusion:
    """Class-conditional diffusion checkpoint with its DDIM sampler."""

    def __init__(self, path, device, timesteps, ddim_steps, guidance):
        ck = torch.load(path, map_location=device, weights_only=False)
        self.class_names = ck["class_names"]
        # Segment checkpoints store seg_len, whole-window checkpoints seq_length.
        self.length = ck.get("seg_len", ck.get("seq_length"))
        self.model = ConditionalUNet1D(num_classes=len(self.class_names), base_ch=ck["base_ch"]).to(device)
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval()
        self.device = device
        self.timesteps = timesteps
        self.ddim_steps = ddim_steps
        self.guidance = guidance
        # Noise schedule identical to the one used for training.
        beta = torch.linspace(0.0001, 0.02, timesteps, device=device)
        self.alpha_bar = torch.cumprod(1.0 - beta, dim=0)

    def sampler(self, cname):
        """Return a sample(n, seed) function generating n windows of class `cname`, rescaled to [0, 1]."""
        class_idx = self.class_names.index(cname)

        def sample(n, seed):
            torch.manual_seed(seed)
            parts = []
            # Generation is split in chunks of at most N_MAX to bound memory use.
            for start in range(0, n, N_MAX):
                m = min(N_MAX, n - start)
                y = torch.full((m,), class_idx, dtype=torch.long, device=self.device)
                with torch.no_grad():
                    x = sample_ddim(self.model, m, self.length, y, self.alpha_bar, self.timesteps,
                                    self.ddim_steps, self.model.null_class_idx, self.guidance, self.device)
                parts.append((((x.cpu().numpy() + 1.0) / 2.0).clip(0, 1))[:, 0, :])
            return np.concatenate(parts)
        return sample


def extract_segments(windows, cname, seg_len):
    """Anomalous interval of every window, resampled to seg_len, with the class-specific detector."""
    labels = np.zeros(len(windows), dtype=int)
    segments, _, _, _ = cu3.extract_anomaly_segments(windows, labels, [cname], seg_len=seg_len)
    return segments


def stage_architectures(args, device, seeds, out_dir, real):
    """Evaluate GAN, WGAN-GP, VAE and the whole-window diffusion model on every class and store the rows with the real-vs-real floor."""
    # The scripts are loaded by path because they are not importable packages
    # and each defines its own Generator class.
    gan = load_module("gan_poc", os.path.join(_SCRIPTS_DIR, "GAN", "GAN_ProofOfConcept.py"))
    wgan = load_module("wgan_poc", os.path.join(_SCRIPTS_DIR, "GAN", "WGAN_ProofOfConcept.py"))
    vae = load_module("vae_poc", os.path.join(_SCRIPTS_DIR, "VAE", "VAE_ProofOfConcept.py"))
    diffusion = Diffusion(args.window_ckpt, device, args.timesteps, args.ddim_steps, args.guidance_scale)

    res = {"seeds": list(seeds), "architectures": {}, "floor": {}}
    for arch in ("GAN", "WGAN-GP", "VAE", "Diffusion (whole window)"):
        res["architectures"][arch] = {}
    for cname in CLASSES:
        # One trained generator per class and architecture; weights are loaded
        # in evaluation mode and never modified.
        samplers = {}
        g = gan.Generator(latent_dim=GAN_LATENT, seq_length=WINDOW_LENGTH).to(device)
        g.load_state_dict(torch.load(os.path.join(_SCRIPTS_DIR, "GAN", f"GAN_Generator_{cname}.pth"),
                                     map_location=device, weights_only=True))
        g.eval()
        samplers["GAN"] = latent_sampler(g, GAN_LATENT, device)
        w = wgan.Generator(latent_dim=GAN_LATENT, seq_length=WINDOW_LENGTH).to(device)
        w.load_state_dict(torch.load(os.path.join(_SCRIPTS_DIR, "GAN", f"WGAN_Generator_{cname}.pth"),
                                     map_location=device, weights_only=True))
        w.eval()
        samplers["WGAN-GP"] = latent_sampler(w, GAN_LATENT, device)
        v = vae.ConvVAE(seq_length=WINDOW_LENGTH, latent_dim=VAE_LATENT).to(device)
        v.load_state_dict(torch.load(os.path.join(_SCRIPTS_DIR, "VAE", f"VAE_Model_{cname}.pth"),
                                     map_location=device, weights_only=True))
        v.eval()
        samplers["VAE"] = latent_sampler(v.decode, VAE_LATENT, device)
        samplers["Diffusion (whole window)"] = diffusion.sampler(cname)

        for arch, sample in samplers.items():
            res["architectures"][arch][cname] = evaluate(real[cname], sample, seeds)
            print(f"[architectures] {arch} / {cname} done", flush=True)
        res["floor"][cname] = floor(real[cname], seeds)
        # The file is rewritten after every class so partial results survive an interruption.
        dump(os.path.join(out_dir, "comparison_architectures.json"), res)


def stage_segments(args, device, seeds, out_dir, real):
    """Compare whole-window and segment-only diffusion at the segment level, class by class, optionally resuming a stored partial result."""
    window_model = Diffusion(args.window_ckpt, device, args.timesteps, args.ddim_steps, args.guidance_scale)
    segment_model = Diffusion(args.segment_ckpt, device, args.timesteps, args.ddim_steps, args.guidance_scale)
    seg_len = segment_model.length

    path = os.path.join(out_dir, "comparison_segments.json")
    res = (load_partial(path, seeds, seg_len=int(seg_len)) if args.resume else None) or {
        "seeds": list(seeds), "seg_len": int(seg_len), "whole_window": {}, "segment_only": {}, "floor": {}}
    for cname in CLASSES:
        if cname in res["floor"]:
            print(f"[segments] {cname} already stored, skipped", flush=True)
            continue
        started = time.time()
        real_seg = extract_segments(real[cname], cname, seg_len)
        window_sample = window_model.sampler(cname)

        # Default arguments bind the current class, avoiding late binding in the closure.
        def from_windows(n, seed, window_sample=window_sample, cname=cname):
            return extract_segments(window_sample(n, seed), cname, seg_len)

        res["whole_window"][cname] = evaluate(real_seg, from_windows, seeds)
        res["segment_only"][cname] = evaluate(real_seg, segment_model.sampler(cname), seeds)
        res["floor"][cname] = floor(real_seg, seeds)
        print(f"[segments] {cname} done in {time.time() - started:.0f} s", flush=True)
        dump(path, res)


def main():
    """Parse the options, load the real NASA windows and run the requested evaluation stages."""
    parser = argparse.ArgumentParser(
        description="Re-evaluate the comparison models under the final evaluation protocol.")
    parser.add_argument("--stage", choices=["architectures", "segments", "all"], default="all")
    parser.add_argument("--dataset-root", type=str, default=None)
    parser.add_argument("--window-ckpt", type=str,
                        default=os.path.join(_ROOT_DIR, "ConditionalDiffusionUNet_NASA.pth"),
                        help="Whole-window conditional diffusion checkpoint (NASA).")
    parser.add_argument("--segment-ckpt", type=str,
                        default=os.path.join(_ROOT_DIR, "ConditionalDiffusionUNet_V3_NASA.pth"),
                        help="Segment-only conditional diffusion checkpoint (NASA).")
    parser.add_argument("--n-seeds", type=int, default=6, help="Number of seeds (0 .. n-1).")
    parser.add_argument("--timesteps", type=int, default=500)
    parser.add_argument("--ddim-steps", type=int, default=50)
    parser.add_argument("--guidance-scale", type=float, default=2.0)
    parser.add_argument("--out-dir", type=str, default=os.path.join(_ROOT_DIR, "ComparisonEvaluation"))
    parser.add_argument("--resume", action="store_true",
                        help="Keep the classes already stored by an interrupted segments stage and compute only the missing ones.")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    device = cu.get_device(args.cpu)
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    seeds = tuple(range(args.n_seeds))
    print(f"Using device: {device}")

    # Real windows are used as stored: no augmentation is applied in this evaluation.
    real = {c: cu.load_fault_windows("NASA", c, args.dataset_root) for c in CLASSES}
    print("Real windows:", {c: len(v) for c, v in real.items()})

    stages = {"architectures": stage_architectures, "segments": stage_segments}
    for name in (stages if args.stage == "all" else [args.stage]):
        stages[name](args, device, seeds, out_dir, real)
    print("Finished. No checkpoint was modified.")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"\n[EvaluateComparisonModels] Fatal error: {exc}", file=sys.stderr)
        sys.exit(1)
