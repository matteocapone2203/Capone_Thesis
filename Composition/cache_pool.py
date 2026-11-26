"""
Cache of the evaluation pool with the file name of every window (read-only on the data).

The file list and the seeded ESA subset reproduce load_fault_windows exactly, so
that the cached rows coincide with the windows of the official pool. Real Nominal
windows of both sources are cached as well (native length).
Output: cache/pool.npy (N, 10000), cache/pool_meta.csv, cache/nominal_<src>.npy,
cache/nominal_<src>.csv.
"""
import glob
import os

import numpy as np
import pandas as pd

ROOT = os.environ.get("TESI_DATASET_ROOT", r"C:\Users\USER\Documents\MATLAB\THESIS\Datasets")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "cache")
L = 10000
SEED = 42
ESA_CAP = 2500
NASA_CLASSES = ["Bias", "Drifting", "Erratic_Behavior", "Spikes"]
ESA_CLASSES = ["Anomalies", "Comm_Gaps", "Rare_Events"]


def files_for(source, cls):
    """File list of a class in the order and subset used by load_fault_windows."""
    if source == "NASA":
        return sorted(glob.glob(os.path.join(ROOT, "Dataset_SMAP_MSL", "Anomalies", cls, "*.npy")))
    files = sorted(glob.glob(os.path.join(ROOT, "Dataset_AI", cls, "*.npy")))
    for extra in ("Dataset_AI_M2", "Dataset_AI_M3"):
        files += sorted(glob.glob(os.path.join(ROOT, extra, cls, "*.npy")))
    if len(files) > ESA_CAP:
        keep = np.sort(np.random.default_rng(SEED).choice(len(files), size=ESA_CAP, replace=False))
        files = [files[i] for i in keep]
    return files


def resample(w, n):
    """Linear resampling to n samples over the same normalised time axis."""
    if len(w) == n:
        return w.astype(np.float32)
    return np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(w)), w).astype(np.float32)


def channel_of(path, source):
    """Channel identifier encoded in the file name."""
    return os.path.basename(path).split("_win_")[0]


def main():
    """Build the real evaluation pool of every class and write the data and metadata to the cache."""
    os.makedirs(OUT, exist_ok=True)
    rows, data = [], []
    for label, (source, cls) in enumerate([("NASA", c) for c in NASA_CLASSES] + [("ESA", c) for c in ESA_CLASSES]):
        for f in files_for(source, cls):
            w = np.load(f).squeeze().astype(np.float64)
            if w.ndim != 1 or not np.all(np.isfinite(w)):
                continue
            data.append(resample(w, L))
            mission = "M1" if source == "NASA" or "Dataset_AI_M" not in f else f.split("Dataset_AI_")[1][:2]
            rows.append(dict(label=label, cls=cls, source=source, path=f, channel=channel_of(f, source),
                             mission=mission, native_len=len(w), win=int(os.path.basename(f).split("_win_")[1][:-4])))
        print(cls, sum(r["cls"] == cls for r in rows), flush=True)
    np.save(os.path.join(OUT, "pool.npy"), np.stack(data))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "pool_meta.csv"), index=False)
    for source, folder in (("NASA", os.path.join(ROOT, "Dataset_SMAP_MSL", "Nominal")),
                           ("ESA", os.path.join(ROOT, "Dataset_AI", "Nominal"))):
        files = sorted(glob.glob(os.path.join(folder, "*.npy")))
        if source == "ESA" and len(files) > 4000:
            keep = np.sort(np.random.default_rng(SEED).choice(len(files), size=4000, replace=False))
            files = [files[i] for i in keep]
        ws = [np.load(f).squeeze().astype(np.float32) for f in files]
        ws_ok = [(f, w) for f, w in zip(files, ws) if w.ndim == 1 and np.all(np.isfinite(w)) and len(w) == len(ws[0])]
        np.save(os.path.join(OUT, f"nominal_{source}.npy"), np.stack([w for _, w in ws_ok]))
        pd.DataFrame(dict(path=[f for f, _ in ws_ok], channel=[channel_of(f, source) for f, _ in ws_ok])).to_csv(
            os.path.join(OUT, f"nominal_{source}.csv"), index=False)
        print("nominal", source, len(ws_ok), len(ws[0]), flush=True)


if __name__ == "__main__":
    main()
