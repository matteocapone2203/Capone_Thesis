"""
Spread of incident rates across nominally identical units, and an a priori rate
interval for spacecraft built without the target.

Part 1: families of identical or near-identical units (wind turbines of one
site, racks of one supercomputer, satellites of one series, years of one
turbine). For every family the standard deviation of the log rate is reported
raw and corrected for Poisson noise: var_true = var(log r) - mean(1 / N_i).
The 90 percent factor exp(2 * 1.645 * sd) is the ratio between the upper and
lower ends of a 90 percent interval.

Part 2: a priori rate interval for a spacecraft, leave one out. The pool holds
the log rates of the other spacecraft (NOAA satellites with at least
MIN_NOAA anomalies, ESA missions other than the target). The 5 and 95 percent
points of the pool form the interval; a second interval is widened so that its
log half-width is never below the identical-unit spread.

Usage: python -I rate_spread.py
Outputs are written to apriori_timing/rates.
"""

import os
import re

import numpy as np
import pandas as pd

ROOT = os.path.join(os.environ.get("TESI_STUDY_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))), r"apriori_timing")
OUT = os.path.join(ROOT, "rates")
MIN_NOAA = 5
MIN_SPAN_DAYS = 30.0
Z90 = 1.645
SERIES = {"GPS": r"^GPS \d", "IRON": r"^IRON \d", "@GG05": r"^@GG05", "@GG04": r"^@GG04",
          "GOES": r"^GOES-", "SBS": r"^SBS\d?\[|^SBS-", "AUSSAT": r"^AUSSAT", "METEOSAT": r"^METEOSAT",
          "Space Shuttle": r"^STS-", "@PN": r"^@PN", "TDRS": r"^TDRS-\d", "SATCOM": r"^SATCOM",
          "DSCS": r"^DSCS", "GMS": r"^GMS-"}


def write_csv(df, name):
    """Write a table as UTF-8 CSV with LF line endings into the output folder."""
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(os.path.join(OUT, name), index=False, encoding="utf-8", lineterminator="\n")


def spread(name, kind, counts, days):
    """Spread of the log rate across nominally identical units, after removing the Poisson part."""
    counts = np.asarray(counts, dtype=float)
    days = np.asarray(days, dtype=float)
    keep = (counts > 0) & (days > 0)
    c, d = counts[keep], days[keep]
    if len(c) < 3:
        return None
    lr = np.log(c / d)
    raw = lr.std(ddof=1)
    corr = np.sqrt(max(0.0, lr.var(ddof=1) - np.mean(1.0 / c)))
    return {"family": name, "kind": kind, "units": len(c), "median count": float(np.median(c)),
            "median rate per year": float(np.median(c / d) * 365.25),
            "max over min rate": float((c / d).max() / (c / d).min()),
            "sd log rate, raw": float(raw), "sd log rate, Poisson corrected": float(corr),
            "90 percent factor, corrected": float(np.exp(2 * Z90 * corr))}


def year_spread(ev, sy, source, label, category=None):
    """Spread of yearly counts inside every unit, pooled across units."""
    e = ev[ev["Source"] == source]
    if category is not None:
        e = e[e["Category"] == category]
    rows, resid, inv = [], [], []
    for s, g in e.groupby("System"):
        lo = pd.to_datetime(sy.loc[s, "Obs start (s)"], unit="s")
        hi = pd.to_datetime(sy.loc[s, "Obs end (s)"], unit="s")
        years = [y for y in range(lo.year, hi.year + 1)
                 if pd.Timestamp(y, 1, 1) >= lo and pd.Timestamp(y + 1, 1, 1) <= hi + pd.Timedelta(days=1)]
        if len(years) < 3:
            continue
        yy = pd.to_datetime(g["Onset (s)"], unit="s").dt.year
        c = np.array([(yy == y).sum() for y in years], dtype=float)
        if np.any(c == 0):
            c = c + 0.5
        lr = np.log(c)
        resid.extend(lr - lr.mean())
        inv.extend(1.0 / c)
        rows.append(len(years))
    if not rows:
        return None
    resid = np.array(resid)
    dof = len(resid) - len(rows)
    var = np.sum(resid ** 2) / dof
    corr = np.sqrt(max(0.0, var - np.mean(inv)))
    return {"family": label, "kind": "years inside one unit", "units": int(np.sum(rows)),
            "median count": float(np.nan), "median rate per year": float(np.nan), "max over min rate": float(np.nan),
            "sd log rate, raw": float(np.sqrt(var)), "sd log rate, Poisson corrected": float(corr),
            "90 percent factor, corrected": float(np.exp(2 * Z90 * corr))}


def noaa_rates(sy):
    """Counts and observed days of the NOAA satellites with enough incidents."""
    n = sy[(sy["Source"] == "NOAA") & (sy["Incidents"] >= MIN_NOAA) & (sy["Observed days"] >= MIN_SPAN_DAYS)].copy()
    n["count"] = n["Incidents"] - 1.0
    n["days"] = n["Observed days"]
    return n


def main():
    """Compute the rate spread of every group of units and write the tables."""
    ev = pd.read_csv(os.path.join(ROOT, "events", "events.csv"), low_memory=False)
    sy = pd.read_csv(os.path.join(ROOT, "events", "systems.csv"))
    syi = sy.set_index("System")
    rows = []

    k = sy[sy["Source"] == "Kelmarsh"]
    rows.append(spread("Kelmarsh turbines, forced outages", "identical units", k["Incidents"], k["Observed days"]))

    h = ev[ev["Source"] == "Hill of Towie"]
    hl = h[h["Category"] == "long shutdown"].groupby("System").size()
    ha = h.groupby("System").size()
    hd = syi.loc[ha.index, "Observed days"]
    rows.append(spread("Hill of Towie turbines, long shutdowns", "identical units", hl.reindex(ha.index).fillna(0), hd))
    rows.append(spread("Hill of Towie turbines, all shutdowns", "identical units", ha, hd))

    b = pd.read_csv(os.path.join(ROOT, "events", "bgl_rack_alert_lines.csv"))
    bdays = float(syi.loc["BGL", "Observed days"])
    ep = []
    for r, g in b.groupby("Rack"):
        t = np.sort(g["t"].to_numpy(dtype=float))
        ep.append((r, int(np.sum(np.r_[True, np.diff(t) > 300]))))
    ep = pd.DataFrame(ep, columns=["Rack", "Episodes"])
    ep = ep[ep["Rack"].astype(str).str.match(r"^R\d")]
    write_csv(ep, "bgl_episodes_per_rack.csv")
    rows.append(spread("BGL racks with at least one alert", "identical units", ep["Episodes"], np.full(len(ep), bdays)))

    n = noaa_rates(sy)
    for fam, pat in SERIES.items():
        sel = n[n["System"].str.contains(pat, regex=True)]
        r = spread(f"NOAA series {fam}", "same satellite series", sel["count"], sel["days"])
        if r is not None:
            r["members"] = ";".join(sel["System"])
            rows.append(r)

    for src, lab, cat in (("Kelmarsh", "Kelmarsh turbines, years", None),
                          ("Hill of Towie", "Hill of Towie turbines, years, long shutdowns", "long shutdown")):
        r = year_spread(ev, syi, src, lab, cat)
        if r is not None:
            rows.append(r)

    fam = pd.DataFrame([r for r in rows if r is not None])
    write_csv(fam, "identical_unit_spread.csv")
    pd.set_option("display.width", 220)
    print(fam.drop(columns=[c for c in ["members"] if c in fam.columns]).to_string(), flush=True)
    sd_floor = float(fam.loc[fam["kind"] == "identical units", "sd log rate, Poisson corrected"].median())
    print(f"identical-unit floor, median corrected sd: {sd_floor:.3f}", flush=True)

    # Part 2: a priori rate for one spacecraft, leave one out.
    esa = sy[sy["Source"] == "ESA"].copy()
    esa["count"] = esa["Incidents"].astype(float)
    esa["days"] = esa["Observed days"]
    pool = pd.concat([n.assign(group="NOAA"), esa.assign(group="ESA")])[["System", "group", "count", "days"]]
    pool["log rate"] = np.log(pool["count"] / pool["days"])
    out = []
    for i, r in pool.iterrows():
        rest = pool[pool["System"] != r["System"]]
        x = rest["log rate"].to_numpy()
        lo, hi = np.percentile(x, [5, 95])
        med = float(np.median(x))
        half = max((hi - lo) / 2, Z90 * sd_floor)
        out.append({"system": r["System"], "group": r["group"], "true rate per year": float(np.exp(r["log rate"]) * 365.25),
                    "count": r["count"], "days": r["days"],
                    "prior median per year": float(np.exp(med) * 365.25),
                    "prior 5% per year": float(np.exp(lo) * 365.25), "prior 95% per year": float(np.exp(hi) * 365.25),
                    "inside": bool(lo <= r["log rate"] <= hi),
                    "inside, widened": bool(med - half <= r["log rate"] <= med + half),
                    "log10 true over prior median": float((r["log rate"] - med) / np.log(10)),
                    "90 percent factor of the prior": float(np.exp(hi - lo))})
    pr = pd.DataFrame(out)
    write_csv(pr, "spacecraft_rate_prior_leave_one_out.csv")
    print(pr[pr["group"] == "ESA"].to_string(), flush=True)
    s = pr.groupby("group")[["inside", "inside, widened"]].mean()
    s["units"] = pr.groupby("group").size()
    s["median abs log10 error"] = pr.groupby("group")["log10 true over prior median"].apply(lambda v: np.median(np.abs(v)))
    write_csv(s.reset_index(), "spacecraft_rate_prior_summary.csv")
    print(s.to_string(), flush=True)

    # Part 3: ESA anomalies only (rare events excluded), against the NOAA pool alone.
    x = n["count"].to_numpy() / n["days"].to_numpy()
    lo, hi = np.percentile(np.log(x), [5, 95])
    med = float(np.median(np.log(x)))
    out = []
    e = ev[ev["Source"] == "ESA"]
    for s_name, g in e.groupby("System"):
        days = float(syi.loc[s_name, "Observed days"])
        for lab, sel in (("anomalies only", g["Category"] == "Anomaly"), ("rare events only", g["Category"] == "Rare Event"),
                         ("both", np.ones(len(g), bool))):
            c = float(np.sum(sel))
            lr = np.log(max(c, 0.5) / days)
            out.append({"system": s_name, "events": lab, "count": c, "rate per year": float(np.exp(lr) * 365.25),
                        "NOAA prior median per year": float(np.exp(med) * 365.25),
                        "NOAA prior 5% per year": float(np.exp(lo) * 365.25),
                        "NOAA prior 95% per year": float(np.exp(hi) * 365.25),
                        "inside": bool(lo <= lr <= hi), "log10 true over prior median": float((lr - med) / np.log(10))})
    ea = pd.DataFrame(out)
    write_csv(ea, "esa_rate_against_noaa_prior.csv")
    print(ea.to_string(), flush=True)


if __name__ == "__main__":
    main()
