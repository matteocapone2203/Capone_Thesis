"""
Determinism check of the timing layer in use before it is frozen.

The incident plans with generated marks and durations in samples
(generated_plan_samples.py) are generated again from scratch into a separate
folder (results/frozen_check), with the same code, seeds and inputs. Every
file opened for reading during the run is recorded through a Python audit
hook, so that the list of inputs of the timing layer is measured and not
written by hand. The modules loaded from BaselineStudy are recorded as well.

Outputs (new names, results/frozen_check): the plan, mapping and summary files
of the rerun, inputs.json (files read, modules loaded, Python and package
versions, hash seed of the process).

Usage: python freeze_rerun.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
CHECK = os.path.join(HERE, "results", "frozen_check")

_READ = set()


def _hook(event, args):
    """Record every regular file opened for reading."""
    if event != "open" or not args or not isinstance(args[0], (str, bytes, os.PathLike)):
        return
    path, mode = args[0], args[1] if len(args) > 1 else None
    if isinstance(mode, str) and any(m in mode for m in "wax+"):
        return
    if isinstance(path, bytes):
        path = path.decode(errors="ignore")
    _READ.add(os.path.abspath(os.fspath(path)))


def project_inputs():
    """Files read from the home folder tree, excluding the Python installation and the outputs of this run."""
    lib = os.path.normcase(os.path.dirname(os.__file__))
    root = os.path.normcase(os.path.expanduser("~"))
    out = []
    for p in sorted(_READ):
        q = os.path.normcase(p)
        if not os.path.isfile(p) or q.startswith(lib) or not q.startswith(root):
            continue
        if q.startswith(os.path.normcase(CHECK)) or "site-packages" in q or "__pycache__" in q:
            continue
        out.append(p)
    return out


if __name__ == "__main__":
    import numpy as np
    import pandas as pd
    import scipy

    os.makedirs(CHECK, exist_ok=True)
    sys.addaudithook(_hook)
    sys.path.insert(0, HERE)
    import generated_plan as GP
    import generated_plan_samples as GPS

    GP.OUT = CHECK
    GP.VARIANT_NAMES["betad"] = (GPS.PREFIX, GPS.NAME)
    GP.place_generated = GPS.place_generated
    sys.argv = [sys.argv[0], "--variant", "betad"]
    GP.main()
    mods = sorted({os.path.abspath(m.__file__) for m in list(sys.modules.values())
                   if getattr(m, "__file__", None)
                   and os.path.normcase(os.path.abspath(m.__file__)).startswith(os.path.normcase(BS))})
    info = dict(inputs=project_inputs(), modules=mods, python=sys.version,
                numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__,
                pythonhashseed=os.environ.get("PYTHONHASHSEED", "random"))
    with open(os.path.join(CHECK, "inputs.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(info, f, indent=1)
    print(f"{len(info['inputs'])} input files, {len(mods)} modules recorded")
