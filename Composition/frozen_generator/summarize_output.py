"""
Summary of a folder written by generate_frozen.py: per split and draw, the
number of planned intervals by category, the share of labeled windows (pooled
and median per channel) and the stream length, against the real held-out half
of the same split. A sample of windows is cut from the stored signals and
checked for length and finite values.

Outputs (in the output folder): summary.csv

Usage: python summarize_output.py NAME
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import generate_frozen as G  # noqa: E402

EP = G.EP

if __name__ == "__main__":
    out = os.path.join(G.OUTPUT, sys.argv[1])
    ch, starts, events = EP.load()
    names = np.unique(ch.index.values)
    rows = []
    for s in sorted(int(d[5:]) for d in os.listdir(out) if d.startswith("split")):
        ref, _ = G.split_channels(s, names)
        lab = {c: EP.window_view(starts[c], *events[c])[0] for c in ref}
        per = [np.mean(v < EP.NOMINAL) for v in lab.values()]
        rows.append(dict(split=s, source="real (held-out half)",
                         intervals=sum(len(events[c][1]) for c in ref),
                         **{k: sum(int((events[c][0] == i).sum()) for c in ref) for i, k in enumerate(EP.CATS)},
                         labeled_share=np.mean(np.concatenate(list(lab.values())) < EP.NOMINAL),
                         median_channel_share=np.median(per)))
        base = os.path.join(out, f"split{s}")
        for d in sorted(int(x[4:]) for x in os.listdir(base) if x.startswith("draw")):
            folder = os.path.join(base, f"draw{d}")
            sch = pd.read_csv(os.path.join(folder, "schedule.csv"))
            win = pd.read_csv(os.path.join(folder, "windows.csv"))
            flag = win.label != "nominal"
            rng = np.random.default_rng([s, d])
            ok = True
            for day in sorted(x for x in os.listdir(folder) if x.startswith("day")):
                for c in rng.choice(ref, 3, replace=False):
                    x, y = G.load_windows(folder, c, int(day[3:]))
                    ok &= x.shape == (len(y), EP.WINDOW) and bool(np.isfinite(x).all())
            rows.append(dict(split=s, source=f"generated, draw {d}", intervals=len(sch),
                             **{k: int((sch.category == k).sum()) for k in EP.CATS},
                             labeled_share=flag.mean(),
                             median_channel_share=flag.groupby(win.channel).mean().median(),
                             windows_readable=ok))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(out, "summary.csv"), index=False, lineterminator="\n")
    pd.set_option("display.width", 200)
    print(t.round(4).to_string(index=False))
