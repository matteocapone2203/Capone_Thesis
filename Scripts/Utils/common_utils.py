"""
Shared infrastructure for the fault-telemetry generative modeling proof-of-concept scripts.

This module is imported by every generative-model script in the project (GAN,
WGAN, VAE, Diffusion, DiffusionUNet, TimeGAN, TimeVAE and related variants) and
centralizes functionality that would otherwise be duplicated across all of
them:
  - reproducible seeding and device selection, including automatic fallback
    to CPU when moving data to the GPU raises a CUDA out-of-memory error;
  - robust dataset loading that raises informative errors (naming the missing
    path or listing the available alternatives) instead of failing deep
    inside array/tensor code when a dataset or fault-class directory is
    missing, empty, or malformed;
  - a standardized evaluation suite (Frechet Distance, ACF-MAD,
    discriminative score, TSTR/TRTR) so that results produced by different
    model architectures remain directly comparable;
  - a shared command-line argument parser so every script can be configured
    (dataset, fault class, hyperparameters, output directory) without editing
    its source code.
"""

import os
import glob
import json
import random
import argparse
import warnings

import numpy as np
import torch
import matplotlib.pyplot as plt
from scipy.linalg import sqrtm, LinAlgWarning


# Reproducibility and device management
def set_seed(seed: int = 42) -> None:
    """Seed the standard library, NumPy and PyTorch (CPU and all CUDA devices) RNGs for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(force_cpu: bool = False) -> torch.device:
    """Select CUDA when available and not overridden, otherwise fall back to CPU."""
    if force_cpu or not torch.cuda.is_available():
        return torch.device("cpu")
    torch.backends.cudnn.benchmark = True  # fixed-length windows -> faster convs
    return torch.device("cuda")


def prepare_tensor_data(data_np: np.ndarray, device: torch.device, transform=None):
    """
    Convert a NumPy array to a float32 tensor and move it onto `device` if it
    fits in memory. If moving the full dataset to the GPU raises a CUDA
    out-of-memory error, the tensor is kept resident on CPU instead, and
    individual batches are moved to the GPU during training via `to_device`.
    """
    tensor = torch.tensor(data_np, dtype=torch.float32)
    if transform is not None:
        tensor = transform(tensor)
    if device.type == "cuda":
        try:
            tensor = tensor.to(device)
            mb = tensor.element_size() * tensor.nelement() / 1e6
            print(f"[prepare_tensor_data] Dataset resident on {device} ({mb:.1f} MB).")
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            print("[prepare_tensor_data] CUDA OOM while moving the full dataset "
                  "to GPU -> keeping it on CPU; batches will be moved to GPU "
                  "individually during training.")
    return tensor


def to_device(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Per-batch move that is a no-op if the tensor is already on `device`."""
    return tensor if tensor.device == device else tensor.to(device, non_blocking=True)


def amp_enabled(device: torch.device, requested: bool) -> bool:
    """AMP only helps on CUDA; silently disabled on CPU regardless of the flag."""
    return bool(requested and device.type == "cuda")


def make_grad_scaler(enabled: bool):
    """Build the loss scaler used with mixed precision; with `enabled=False` it behaves as a pass-through."""
    return torch.amp.GradScaler(enabled=enabled)


def autocast_ctx(device: torch.device, enabled: bool):
    """Context manager running the forward pass in reduced precision on `device` when `enabled` is True."""
    return torch.autocast(device_type=device.type, enabled=enabled)


# Dataset resolution and robust loading
# Root folder of the prepared datasets; the environment variable takes
# precedence so that the scripts run unchanged on another machine.
DEFAULT_DATASET_ROOT = os.environ.get(
    "TESI_DATASET_ROOT", r"C:\Users\USER\Documents\MATLAB\THESIS\Datasets"
)

# The NASA (SMAP/MSL) dataset uses a 6-class fault taxonomy (Bias, Drifting,
# Erratic_Behavior, Spikes, Stuck, Data_Loss), one subfolder per class,
# located directly under Dataset_SMAP_MSL/Anomalies. The ESA dataset uses a
# different, 4-category routing scheme (Anomalies, Comm_Gaps, Rare_Events,
# Nominal), one subfolder per category, located directly under Dataset_AI
# rather than nested under an "Anomalies" folder. The two datasets do not
# share class names, so passing a NASA class name (e.g. "Spikes") with
# --dataset ESA will raise a FileNotFoundError below that lists the folders
# that actually exist for that dataset.
_FAULT_CLASS_SUGGESTIONS = {
    "NASA": ["Bias", "Drifting", "Erratic_Behavior", "Spikes", "Stuck", "Data_Loss"],
    "ESA": ["Anomalies", "Comm_Gaps", "Rare_Events", "Nominal"],
}


def resolve_dataset_dir(dataset: str, root: str = None) -> str:
    """Map a dataset name ('NASA' or 'ESA') to its on-disk directory under `root`."""
    root = root or DEFAULT_DATASET_ROOT
    dataset = dataset.upper()
    if dataset == "NASA":
        return os.path.join(root, "Dataset_SMAP_MSL", "Anomalies")
    elif dataset == "ESA":
        return os.path.join(root, "Dataset_AI")
    raise ValueError(f"Unknown dataset '{dataset}'. Expected 'NASA' or 'ESA'.")


# Output folders of the additional ESA missions (ESA_Mission.m). When present,
# they are pooled with the Mission 1 folder (Dataset_AI) for the ESA dataset.
ESA_EXTRA_OUTPUT_DIRS = ["Dataset_AI_M2", "Dataset_AI_M3"]


def resolve_dataset_dirs(dataset: str, root: str = None) -> list:
    """
    All on-disk directories that make up a dataset: the primary directory
    from `resolve_dataset_dir` plus, for ESA, the Mission 2/3 output folders
    that exist under the same root.
    """
    primary = resolve_dataset_dir(dataset, root)
    dirs = [primary]
    if dataset.upper() == "ESA":
        base = os.path.dirname(primary)
        for name in ESA_EXTRA_OUTPUT_DIRS:
            extra = os.path.join(base, name)
            if os.path.isdir(extra):
                dirs.append(extra)
    return dirs


def load_fault_windows(dataset: str, fault_class: str, root: str = None,
                        min_samples: int = 4, max_windows: int = None,
                        seed: int = 42) -> np.ndarray:
    """
    Load every 1D telemetry window (.npy file) for a given dataset/fault
    class into a single (N, L) float32 array, where N is the number of
    windows and L is the (common) window length. Raises informative,
    actionable errors instead of a low-level shape mismatch, so that a wrong
    path or an empty class directory tells the caller exactly what to fix.

    For ESA the class folders of every available mission output are pooled.
    If `max_windows` is given and more files exist, a seeded uniform random
    subset of the pooled file list is loaded.
    """
    dataset_dir = resolve_dataset_dir(dataset, root)
    if not os.path.isdir(dataset_dir):
        raise FileNotFoundError(
            f"Dataset directory not found: {dataset_dir}\n"
            f"-> Run the MATLAB data-preparation pipeline first "
            f"(SMAP_MSL_Pipeline.m for NASA, ESA.m for ESA), or set the "
            f"TESI_DATASET_ROOT environment variable / --dataset-root flag "
            f"to point at your Datasets folder."
        )

    class_dir = os.path.join(dataset_dir, fault_class)
    if not os.path.isdir(class_dir):
        available = sorted(
            d for d in os.listdir(dataset_dir)
            if os.path.isdir(os.path.join(dataset_dir, d))
        )
        raise FileNotFoundError(
            f"Fault-class directory not found: {class_dir}\n"
            f"-> Available classes in {dataset_dir}: "
            f"{', '.join(available) if available else '(none)'}"
        )

    npy_files = sorted(glob.glob(os.path.join(class_dir, "*.npy")))
    for extra_dir in resolve_dataset_dirs(dataset, root)[1:]:
        npy_files += sorted(glob.glob(os.path.join(extra_dir, fault_class, "*.npy")))
    if not npy_files:
        raise FileNotFoundError(f"No '.npy' windows found in {class_dir}.")
    if max_windows is not None and len(npy_files) > max_windows:
        rng = np.random.default_rng(seed)
        keep = np.sort(rng.choice(len(npy_files), size=max_windows, replace=False))
        npy_files = [npy_files[i] for i in keep]

    # Load each window individually and reject anything that would break the
    # eventual np.stack: unreadable files, non-1D arrays, windows of a length
    # different from the first one seen, and windows containing NaN/Inf.
    raw, skipped, ref_len = [], [], None
    for f in npy_files:
        try:
            w = np.load(f).squeeze()
        except Exception as exc:  # corrupted file, unreadable, etc.
            skipped.append((f, str(exc)))
            continue
        if w.ndim != 1:
            skipped.append((f, f"unexpected shape {w.shape} (expected 1D)"))
            continue
        if ref_len is None:
            ref_len = w.shape[0]
        elif w.shape[0] != ref_len:
            skipped.append((f, f"length {w.shape[0]} != expected {ref_len}"))
            continue
        if not np.all(np.isfinite(w)):
            skipped.append((f, "contains NaN/Inf"))
            continue
        raw.append(w)

    if skipped:
        print(f"[load_fault_windows] Skipped {len(skipped)}/{len(npy_files)} "
              f"malformed files:")
        for f, reason in skipped[:5]:
            print(f"    - {os.path.basename(f)}: {reason}")
        if len(skipped) > 5:
            print(f"    ... and {len(skipped) - 5} more")

    if len(raw) < min_samples:
        raise RuntimeError(
            f"Only {len(raw)} valid windows remain in {class_dir} after "
            f"filtering (need >= {min_samples}). Cannot train a generative "
            f"model reliably on this few samples without augmentation."
        )

    data = np.stack(raw).astype(np.float32)
    print(f"[load_fault_windows] Loaded {data.shape[0]} windows of length "
          f"{data.shape[1]} for dataset={dataset}, class={fault_class}")
    return data


def load_all_classes(dataset: str, classes=None, root: str = None,
                      min_samples: int = 4, augment_threshold: int = None,
                      seed: int = 42) -> tuple:
    """
    Like `load_fault_windows`, but pools every requested class of a dataset
    into a single (N, L) array plus a matching integer label array, for
    training one class-conditional model instead of a separate model per
    class.

    If `classes` is None, every subfolder of the dataset directory that
    contains at least one valid window is auto-discovered and used as a
    class. This allows the same code path to serve both NASA's
    mechanism-based fault taxonomy (Bias/Drifting/Erratic_Behavior/Spikes/...)
    and ESA's event-routing taxonomy (Anomalies/Comm_Gaps/Rare_Events/Nominal)
    without hardcoding either one, since the two datasets do not share class
    names.

    If `augment_threshold` is given, each class is independently passed
    through `augment_if_scarce` (so a scarce class, e.g. one with very few
    real windows, is expanded) before pooling, so that the resulting label
    balance reflects genuine class scarcity rather than being additionally
    skewed by it.
    """
    dataset_dir = resolve_dataset_dir(dataset, root)
    if not os.path.isdir(dataset_dir):
        raise FileNotFoundError(
            f"Dataset directory not found: {dataset_dir}\n"
            f"-> Run the MATLAB data-preparation pipeline first "
            f"(SMAP_MSL_Pipeline.m for NASA, ESA.m for ESA), or set the "
            f"TESI_DATASET_ROOT environment variable / --dataset-root flag "
            f"to point at your Datasets folder."
        )
    if classes is None:
        # Auto-discover classes from the subfolders actually present.
        classes = sorted(
            d for d in os.listdir(dataset_dir)
            if os.path.isdir(os.path.join(dataset_dir, d))
        )

    # Load and pool each class in turn, assigning it the next integer label.
    # Classes that fail to load, or whose window length disagrees with the
    # classes already pooled, are skipped with a warning rather than aborting
    # the whole run.
    all_data, all_labels, kept_classes, ref_len = [], [], [], None
    for cls in classes:
        try:
            data = load_fault_windows(dataset, cls, root, min_samples=min_samples)
        except (FileNotFoundError, RuntimeError) as exc:
            print(f"[load_all_classes] Skipping class '{cls}': {exc}")
            continue
        if ref_len is None:
            ref_len = data.shape[1]
        elif data.shape[1] != ref_len:
            print(f"[load_all_classes] Skipping class '{cls}': window length "
                  f"{data.shape[1]} != {ref_len} (length of other pooled classes)")
            continue
        if augment_threshold is not None:
            data = augment_if_scarce(data, threshold=augment_threshold, seed=seed)
        all_data.append(data)
        all_labels.append(np.full(data.shape[0], len(kept_classes), dtype=np.int64))
        kept_classes.append(cls)

    if not kept_classes:
        raise RuntimeError(f"No usable classes found for dataset={dataset} in {dataset_dir}.")

    # Concatenate the per-class arrays into the final pooled dataset and
    # report the resulting per-class counts for a quick sanity check.
    pooled_data = np.concatenate(all_data, axis=0)
    pooled_labels = np.concatenate(all_labels, axis=0)
    summary = ", ".join(
        f"{c}={int((pooled_labels == i).sum())}" for i, c in enumerate(kept_classes)
    )
    print(f"[load_all_classes] Pooled {pooled_data.shape[0]} windows across "
          f"{len(kept_classes)} classes ({dataset}): {summary}")
    return pooled_data, pooled_labels, kept_classes


def augment_if_scarce(data: np.ndarray, threshold: int = 500, factor: int = 10,
                       noise_std: float = 0.02, seed: int = 42,
                       value_range=(0.0, 1.0)) -> np.ndarray:
    """
    Expand a small dataset via Gaussian-jitter augmentation: `factor`
    additional noisy copies of the data are generated and concatenated to the
    original. This is a no-op once the dataset already has at least
    `threshold` samples.
    """
    n = data.shape[0]
    if n >= threshold:
        return data
    rng = np.random.default_rng(seed)
    print(f"[augment_if_scarce] {n} samples < {threshold}: expanding via "
          f"Gaussian jitter (x{factor + 1}, std={noise_std}).")
    # Build `factor` jittered copies of the data plus the original, then clip
    # to the valid value range to keep the augmented samples physically
    # plausible.
    copies = [data]
    for _ in range(factor):
        noise = rng.normal(0, noise_std, data.shape).astype(np.float32)
        copies.append(data + noise)
    aug = np.concatenate(copies, axis=0)
    lo, hi = value_range
    return np.clip(aug, lo, hi)


# Standardized evaluation suite
def extract_features(x: np.ndarray) -> np.ndarray:
    """Compute 6 hand-crafted summary features per window: mean, std, min, max, range and lag-1 autocorrelation. Input (N, L) -> output (N, 6)."""
    x = np.asarray(x)
    mean = x.mean(axis=1)
    std = x.std(axis=1)
    mn = x.min(axis=1)
    mx = x.max(axis=1)
    rng = mx - mn
    # Lag-1 autocorrelation coefficient per window; windows with (near) zero
    # variance would otherwise produce an undefined correlation, so they are
    # assigned 0 instead.
    lag1 = np.empty(x.shape[0])
    for i, row in enumerate(x):
        if np.std(row) > 1e-8:
            lag1[i] = np.corrcoef(row[:-1], row[1:])[0, 1]
        else:
            lag1[i] = 0.0
    lag1 = np.nan_to_num(lag1)
    return np.stack([mean, std, mn, mx, rng, lag1], axis=1)


def compute_acf(x: np.ndarray, n_lags: int = 20) -> np.ndarray:
    """Compute the per-sample autocorrelation function up to `n_lags`. Input (N, L) -> output (N, n_lags + 1)."""
    x = np.asarray(x)
    out = np.zeros((x.shape[0], n_lags + 1))
    for i, row in enumerate(x):
        row = row - row.mean()
        denom = np.sum(row ** 2)
        if denom < 1e-12:
            continue
        for lag in range(n_lags + 1):
            out[i, lag] = 1.0 if lag == 0 else np.sum(row[:-lag] * row[lag:]) / denom
    return out


def frechet_distance(real: np.ndarray, synthetic: np.ndarray) -> float:
    """Compute the Frechet Distance between the real and synthetic distributions in the 6-D feature space (lower is better; 0 means identical mean/covariance)."""
    f_real, f_synth = extract_features(real), extract_features(synthetic)
    mu1, mu2 = f_real.mean(axis=0), f_synth.mean(axis=0)
    sigma1 = np.cov(f_real, rowvar=False)
    sigma2 = np.cov(f_synth, rowvar=False)
    diff = mu1 - mu2
    # The matrix square root of the covariance product may return either a
    # bare array or a (result, error estimate) tuple depending on the scipy
    # version, so both forms are handled below. A near-singular product
    # matrix is expected with few or undertrained samples, so its warning is
    # suppressed rather than surfaced as if it were an error.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=LinAlgWarning)
        result = sqrtm(sigma1 @ sigma2)
    covmean = result[0] if isinstance(result, tuple) else result
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    if not np.all(np.isfinite(covmean)):
        raise np.linalg.LinAlgError("sqrtm produced a non-finite result (degenerate covariance)")
    fd = diff @ diff + np.trace(sigma1 + sigma2 - 2 * covmean)
    return float(np.real(fd))


def acf_mad(real: np.ndarray, synthetic: np.ndarray, n_lags: int = 20) -> float:
    """Mean absolute difference between the average real and synthetic autocorrelation functions (lower means the synthetic data better preserves temporal structure)."""
    acf_real = compute_acf(real, n_lags).mean(axis=0)
    acf_synth = compute_acf(synthetic, n_lags).mean(axis=0)
    return float(np.mean(np.abs(acf_real - acf_synth)))


def discriminative_score(real: np.ndarray, synthetic: np.ndarray, seed: int = 42):
    """
    Post-hoc classifier score: train a classifier to distinguish real (label
    1) from synthetic (label 0) windows on held-out data, then report
    |accuracy - 0.5|. A score of 0 means the classifier cannot do better than
    chance (synthetic data indistinguishable from real), while 0.5 means it
    perfectly separates the two. Returns None (rather than NaN) when there is
    not enough data for a meaningful train/test split, so that callers can
    represent "not computable" explicitly.
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score

    if len(real) < 10 or len(synthetic) < 10:
        return None
    # Build a binary classification dataset from the hand-crafted features of
    # both real and synthetic windows, with a stratified train/test split.
    X = np.concatenate([extract_features(real), extract_features(synthetic)], axis=0)
    y = np.concatenate([np.ones(len(real)), np.zeros(len(synthetic))])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=seed, stratify=y
    )
    clf = RandomForestClassifier(n_estimators=100, random_state=seed)
    clf.fit(X_train, y_train)
    acc = accuracy_score(y_test, clf.predict(X_test))
    return float(abs(acc - 0.5))


def tstr_score(real: np.ndarray, synthetic: np.ndarray, seed: int = 42):
    """
    Train-on-Synthetic-Test-on-Real evaluation: a lightweight regressor
    predicts one feature (peak-to-peak range, used as a proxy for fault
    severity) from the other five hand-crafted features. It is trained once
    on real data (the TRTR baseline) and once on synthetic data (TSTR), with
    both variants evaluated on the same held-out real windows. A
    TSTR/TRTR MAE ratio close to 1 indicates that the synthetic data
    preserves the predictive signal present in the real data. This regressor
    is a lightweight stand-in for a full forecasting model, used to keep the
    evaluation inexpensive. Returns None when either set has fewer than 10
    windows.
    """
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import mean_absolute_error

    if len(real) < 10 or len(synthetic) < 10:
        return None
    feats_real = extract_features(real)
    feats_synth = extract_features(synthetic)
    target_idx = 4  # 'range'
    input_idx = [i for i in range(feats_real.shape[1]) if i != target_idx]

    # Split only the real data into train/test; the synthetic regressor is
    # trained on the full synthetic set but evaluated on the same real
    # held-out targets as the TRTR baseline, for a like-for-like comparison.
    Xr_train, Xr_test, yr_train, yr_test = train_test_split(
        feats_real[:, input_idx], feats_real[:, target_idx],
        test_size=0.3, random_state=seed
    )

    trtr = RandomForestRegressor(n_estimators=100, random_state=seed)
    trtr.fit(Xr_train, yr_train)
    trtr_mae = mean_absolute_error(yr_test, trtr.predict(Xr_test))

    tstr = RandomForestRegressor(n_estimators=100, random_state=seed)
    tstr.fit(feats_synth[:, input_idx], feats_synth[:, target_idx])
    tstr_mae = mean_absolute_error(yr_test, tstr.predict(Xr_test))

    return {
        "trtr_mae": float(trtr_mae),
        "tstr_mae": float(tstr_mae),
        "tstr_trtr_ratio": float(tstr_mae / max(trtr_mae, 1e-8)),
    }


def evaluate_synthetic_quality(real: np.ndarray, synthetic: np.ndarray,
                                label: str = "", n_lags: int = 20,
                                seed: int = 42) -> dict:
    """Run the full standardized evaluation suite and print a summary; this is the single entry point every script calls after training/generation."""
    results = {}

    def _safe(name, fn):
        # Run a single metric, catching any exception so that one failing
        # metric (e.g. due to too little data) does not abort the others.
        """Call a function and return None when it raises an exception."""
        try:
            return fn()
        except Exception as exc:
            print(f"[evaluate_synthetic_quality] {name} failed: {exc}")
            return None

    results["frechet_distance"] = _safe("Frechet Distance", lambda: frechet_distance(real, synthetic))
    results["acf_mad"] = _safe("ACF MAD", lambda: acf_mad(real, synthetic, n_lags))
    results["discriminative_score"] = _safe("discriminative score", lambda: discriminative_score(real, synthetic, seed))
    results["tstr"] = _safe("TSTR", lambda: tstr_score(real, synthetic, seed))

    print(f"\n{'=' * 60}\nSTANDARDIZED EVALUATION{' — ' + label if label else ''}\n{'=' * 60}")
    fd = results["frechet_distance"]
    print(f"  Frechet Distance      : {fd:.4f}" if fd is not None else "  Frechet Distance      : N/A")
    mad = results["acf_mad"]
    print(f"  ACF MAD               : {mad:.4f}" if mad is not None else "  ACF MAD               : N/A")
    ds = results["discriminative_score"]
    print(f"  Discriminative score  : {ds:.4f} (0=indistinguishable, 0.5=trivial)"
          if ds is not None else "  Discriminative score  : N/A (too few samples)")
    tstr = results["tstr"]
    if tstr is not None:
        print(f"  TSTR/TRTR MAE ratio   : {tstr['tstr_trtr_ratio']:.3f} "
              f"(TRTR={tstr['trtr_mae']:.4f}, TSTR={tstr['tstr_mae']:.4f})")
    else:
        print("  TSTR/TRTR MAE ratio   : N/A (too few samples)")
    print(f"{'=' * 60}\n")
    return results


def save_metrics_json(results: dict, path: str) -> None:
    """Serialize an evaluation results dictionary to a JSON file, mapping any non-serializable value (e.g. a numpy scalar the default encoder cannot handle) to null."""
    with open(path, "w") as f:
        json.dump(results, f, indent=2, default=lambda o: None)
    print(f"[save_metrics_json] Saved metrics to {path}")


# Plotting
def plot_real_vs_synthetic(real: np.ndarray, synthetic: np.ndarray, title_prefix: str,
                            out_path: str, n_show: int = 5) -> None:
    """Save a side-by-side figure comparing a few real windows against a few generated ones, for a quick visual sanity check."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    axes[0].set_title(f"Real '{title_prefix}' Windows")
    for i in range(min(n_show, len(real))):
        axes[0].plot(real[i], alpha=0.8)
    axes[0].grid(True)
    axes[1].set_title(f"Generated '{title_prefix}'")
    for i in range(min(n_show, len(synthetic))):
        axes[1].plot(synthetic[i], linestyle="--", alpha=0.8)
    axes[1].grid(True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[plot_real_vs_synthetic] Saved to {out_path}")


# Shared CLI
def build_arg_parser(default_epochs: int, default_batch_size: int,
                      default_fault_class: str = "Spikes",
                      description: str = "") -> argparse.ArgumentParser:
    """Build the command-line argument parser shared by every training script, pre-populated with dataset/training defaults that each caller can override."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--dataset", type=str, default="NASA", choices=["NASA", "ESA"],
                    help="Which prepared dataset to load windows from.")
    p.add_argument("--fault-class", type=str, default=default_fault_class,
                    help="Fault taxonomy class folder to train on "
                         "(Bias, Drifting, Erratic_Behavior, Spikes, Stuck, Data_Loss).")
    p.add_argument("--dataset-root", type=str, default=None,
                    help="Override the Datasets root folder "
                         "(default: %s or $TESI_DATASET_ROOT)." % DEFAULT_DATASET_ROOT)
    p.add_argument("--epochs", type=int, default=default_epochs)
    p.add_argument("--batch-size", type=int, default=default_batch_size)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true", help="Force CPU even if CUDA is available.")
    p.add_argument("--no-amp", dest="amp", action="store_false", default=True,
                    help="Disable mixed-precision training (enabled by default on CUDA).")
    p.add_argument("--n-synth", type=int, default=20, help="Number of synthetic windows to generate.")
    p.add_argument("--out-dir", type=str, default=None,
                    help="Output directory for plots/weights/metrics (default: script directory).")
    p.add_argument("--augment-threshold", type=int, default=500,
                    help="Apply Gaussian-jitter augmentation if the class has fewer samples than this.")
    return p


def resolve_out_dir(args, script_file: str) -> str:
    """Resolve the output directory: the value of --out-dir if given, otherwise the calling script's own directory. Creates the directory if missing."""
    out_dir = args.out_dir or os.path.dirname(os.path.abspath(script_file))
    os.makedirs(out_dir, exist_ok=True)
    return out_dir
