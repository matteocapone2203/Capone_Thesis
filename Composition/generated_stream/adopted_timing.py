"""
Frozen timing layer of the mission 1 long streams (2026-11-12).

The timing layer decides when an incident starts, which channels it reaches,
with which delays, for how long and how many times a channel repeats inside
the incident. It is frozen in the following configuration:

  onsets     incident process "incidents, full" of hybrid/hybrid_events.py
             (Weibull base, Hawkes excitation, telecommand gain), fitted on the
             incidents of the fitting half of the channels
  marks      generated from scratch (generated_marks levels 1, 2 and 3), with
             the empirical beta distribution of the incident durations and
             repeats shared inside the incident (variant betad of
             generated_plan.py)
  lengths    interval length in samples of the source channel, at the same
             quantile as the generated duration within its type and draw
             (generated_plan_samples.py)
  placement  matched pairing of fitting and held-out channels, onset rule of
             the hybrid layer
  split      half = numpy.random.default_rng(seed).choice(channels, n // 2),
             seeds 0 to 5, first draw of each seed written as the plan

Streams use the corrected background of
background_chain/adopted_stream_background.py through stream_samples.py
(layer generated_marks_samples_bgfix). The copied-incident layer of
hybrid/adopted_incident_layer.py stays as the comparison reference.

Checks behind the freeze (three Simulink days, corrected background, matched
normalization; real held-out half in brackets):
  labeled share   plans 0.048 pooled (0.048); streams median 0.046 (0.035)
  downstream      balanced accuracy 0.677, AUC 0.767 (0.732, 0.819); copied
                  incidents 0.669, 0.753
  forest          labeled windows 0.282, all windows 0.314 (lower is better;
                  copied incidents 0.262, 0.307)
  detector        event-wise corrected F0.5 0.197 (0.206)
  Simulink        replay through the acquisition chain, 30 parts with
                  maximum absolute difference 0, shaping filter 1.5e-14
  determinism     plans generated again from scratch (freeze_rerun.py) and
                  compared byte by byte with the plans in use
Declared limit: the duration in seconds of the held-out incidents is
reproduced with a distance ratio of 2.09 to the real-against-real distance.

The manifest (results/frozen_timing_manifest.json) stores the SHA-256 hash of
the plans, the mappings, every input file read while generating them and every
module loaded from BaselineStudy. It is written once and never overwritten.

Usage:
  python adopted_timing.py           prints the configuration
  python adopted_timing.py build     writes the manifest (after freeze_rerun.py)
  python adopted_timing.py verify    recomputes the hashes against the manifest
"""
import datetime
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)

SEEDS = tuple(range(6))
PLAN = os.path.join(HERE, "results", "generated_samples_plan_seed{seed}.csv")
MAPPING = os.path.join(HERE, "results", "generated_samples_mapping_seed{seed}.csv")
PLAN_SCRIPT = os.path.join(HERE, "generated_plan_samples.py")
ONSET_PROCESS = "incidents, full"
STREAM_ENTRY = os.path.join(HERE, "stream_samples.py")
LAYER = "generated_marks_samples_bgfix"
BACKGROUND = os.path.join(BS, "background_chain", "adopted_stream_background.py")
SIMULINK_CHECK = os.path.join(HERE, "results", "simcheck_samples", "simcheck_background.json")
REFERENCE_LAYER = os.path.join(BS, "hybrid", "adopted_incident_layer.py")
RERUN = os.path.join(HERE, "results", "frozen_check")
MANIFEST = os.path.join(HERE, "results", "frozen_timing_manifest.json")


def sha256(path):
    """SHA-256 digest of a file, read in blocks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def rel(path):
    """Path relative to the home folder, for a manifest readable on the same machine."""
    return os.path.relpath(path, os.path.expanduser("~"))


def outputs():
    """Paths of the frozen plan and mapping files of every seed."""
    return [p.format(seed=s) for s in SEEDS for p in (PLAN, MAPPING)]


def build():
    """Write the manifest of the frozen timing layer; an existing manifest is never overwritten."""
    if os.path.exists(MANIFEST):
        sys.exit(f"{MANIFEST} exists and is never overwritten; use verify.")
    with open(os.path.join(RERUN, "inputs.json"), encoding="utf-8") as f:
        info = json.load(f)
    rerun = {}
    for p in outputs():
        q = os.path.join(RERUN, os.path.basename(p))
        rerun[os.path.basename(p)] = sha256(p) == sha256(q)
    data = [p for p in info["inputs"] if not p.endswith(".py")]
    scripts = sorted(set(info["modules"]) | {PLAN_SCRIPT, STREAM_ENTRY, BACKGROUND, os.path.abspath(__file__)})
    man = dict(created=datetime.datetime.now().isoformat(timespec="seconds"),
               configuration=dict(onset_process=ONSET_PROCESS, seeds=list(SEEDS), layer=LAYER,
                                  plan_script=rel(PLAN_SCRIPT), stream_entry=rel(STREAM_ENTRY),
                                  background=rel(BACKGROUND), simulink_check=rel(SIMULINK_CHECK),
                                  reference_layer=rel(REFERENCE_LAYER)),
               environment={k: info[k] for k in ("python", "numpy", "pandas", "scipy", "pythonhashseed")},
               rerun_identical=rerun,
               files={group: {rel(p): sha256(p) for p in paths}
                      for group, paths in (("outputs", outputs()), ("inputs", data), ("scripts", scripts),
                                           ("checks", [SIMULINK_CHECK]))})
    with open(MANIFEST, "w", encoding="utf-8", newline="\n") as f:
        json.dump(man, f, indent=1)
    n = {g: len(v) for g, v in man["files"].items()}
    print(f"manifest written: {n}; rerun identical {sum(rerun.values())} of {len(rerun)}")
    return man


def verify():
    """Check the frozen files and the inputs against the manifest digests."""
    with open(MANIFEST, encoding="utf-8") as f:
        man = json.load(f)
    home = os.path.expanduser("~")
    bad = []
    for group, files in man["files"].items():
        for p, h in files.items():
            q = os.path.join(home, p)
            if not os.path.exists(q):
                bad.append((group, p, "missing"))
            elif sha256(q) != h:
                bad.append((group, p, "changed"))
    total = sum(len(v) for v in man["files"].values())
    for g, p, why in bad:
        print(f"{why:8s} {g:8s} {p}")
    print(f"{total - len(bad)} of {total} files unchanged since {man['created']}")
    return not bad


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "build":
        build()
    elif cmd == "verify":
        sys.exit(0 if verify() else 1)
    else:
        for k in ("SEEDS", "PLAN", "MAPPING", "PLAN_SCRIPT", "ONSET_PROCESS", "STREAM_ENTRY", "LAYER",
                  "BACKGROUND", "SIMULINK_CHECK", "REFERENCE_LAYER", "MANIFEST"):
            print(f"{k:16s} {globals()[k]}")
