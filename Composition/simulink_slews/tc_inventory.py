"""
Inventory of the telecommands of ESA missions 1 and 2: executions per day, the
sets used in the slowness analysis and their typical spacing.

Output (simulink_slews/results): tc_inventory.csv, tc_types_<m>.csv
Usage: python tc_inventory.py
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import slews_common as S  # noqa: E402


def main():
    """Count the telecommand executions per day and per type of every mission and write the table."""
    rows = []
    for m in (1, 2, 3):
        tcs, prio = S.load_telecommands(m)
        if not tcs:
            rows.append(dict(mission=m, set="none", types=0, executions=0))
            continue
        allt = np.concatenate(list(tcs.values()))
        span_days = (allt.max() - allt.min()) / 86400
        types = pd.DataFrame(dict(telecommand=list(tcs), executions=[len(v) for v in tcs.values()],
                                  priority=[prio.get(k) for k in tcs]))
        types["per_day"] = types.executions / span_days
        types["first"] = [pd.Timestamp(v[0], unit="s").isoformat() for v in tcs.values()]
        types["last"] = [pd.Timestamp(v[-1], unit="s").isoformat() for v in tcs.values()]
        S.write_csv(types.sort_values("executions"), f"tc_types_{m}.csv")
        sets = S.telecommand_sets(tcs, prio, span_days)
        for name, t in sets.items():
            gaps = np.diff(t) / 3600
            gaps = gaps[gaps > 0]
            rows.append(dict(mission=m, set=name, types=int(sum(1 for _ in tcs)) if name == "all" else None,
                             executions=len(t), per_day=len(t) / span_days,
                             median_gap_h=float(np.median(gaps)) if len(gaps) else np.nan,
                             p90_gap_h=float(np.percentile(gaps, 90)) if len(gaps) else np.nan,
                             span_days=span_days))
        rows[-len(sets)]["types"] = len(tcs)
        rate = types.per_day
        for name, thr in (("sparse types", 1 / 30), ("very sparse types", 1 / 180)):
            for r in rows[-len(sets):]:
                if r["set"] == name:
                    r["types"] = int((rate <= thr).sum())
        for r in rows[-len(sets):]:
            if r["set"] == "priority >= 2":
                r["types"] = int((types.priority >= 2).sum())
        print(f"mission {m}: priorities {types.priority.value_counts().sort_index().to_dict()}", flush=True)
    d = pd.DataFrame(rows)
    S.write_csv(d, "tc_inventory.csv")
    pd.set_option("display.width", 200)
    print(d.round(3).to_string())


if __name__ == "__main__":
    main()
