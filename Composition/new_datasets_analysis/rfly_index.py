"""RflyMAD real flights: index of the flights, fault identifiers and fault injection times.

Source (read only): Datasets_Esterni/RflyMAD/Real-Motor.zip, Real-Sensors.zip, Real-No_Fault.zip.
The archives are read in place, without extraction. Each flight folder holds a TestInfo workbook
(fault identifier, parameters, injection and end times of the test sequence) and the PX4 log topics
as CSV files. The injection instant on the log clock is the first message of the rfly_ctrl_lxl topic
whose id differs from the idle value 1500.
Output: cache/rfly_index.csv.
"""
import io
import os
import re
import sys
import zipfile
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd

from new_common import CACHE, EXT

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = os.path.join(EXT, "RflyMAD")
ZIPS = {"Real-Motor.zip": "motor", "Real-Sensors.zip": "sensor", "Real-No_Fault.zip": "no fault"}
NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
IDLE = 1500


def read_xlsx(data):
    """Key-value pairs of the first sheet (column A to column B), read from the XML."""
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        ss = []
        if "xl/sharedStrings.xml" in z.namelist():
            for si in ET.fromstring(z.read("xl/sharedStrings.xml")).iter(NS + "si"):
                ss.append("".join(t.text or "" for t in si.iter(NS + "t")))
        out = {}
        for r in ET.fromstring(z.read("xl/worksheets/sheet1.xml")).iter(NS + "row"):
            row = {}
            for c in r.iter(NS + "c"):
                v = c.find(NS + "v")
                val = None if v is None else v.text
                if c.get("t") == "s" and val is not None:
                    val = ss[int(val)]
                row[re.sub(r"\d", "", c.get("r"))] = val
            if row.get("A") is not None:
                out[row["A"].strip()] = row.get("B")
    return out


def numbers(s):
    """Numbers found in a text field."""
    return [float(v) for v in re.findall(r"-?\d+\.?\d*(?:e-?\d+)?", s or "")]


def index_zip(zname):
    """Index rows of the flights inside one archive."""
    rows = []
    with zipfile.ZipFile(os.path.join(ROOT, zname)) as z:
        names = z.namelist()
        flights = sorted({n.rsplit("/", 1)[0] for n in names if n.endswith(".xlsx")})
        for fl in flights:
            xl = [n for n in names if n.startswith(fl + "/") and n.endswith(".xlsx")][0]
            info = read_xlsx(z.read(xl))
            ctrl = [n for n in names if n.startswith(fl + "/log_") and n.endswith("_rfly_ctrl_lxl_0.csv")]
            sc = [n for n in names if n.startswith(fl + "/log_") and n.endswith("_sensor_combined_0.csv")]
            row = {"Zip": zname, "Group": ZIPS[zname], "Flight": fl, "Folder": fl.split("/")[0],
                   "Mode": fl.split("/")[0].split("-")[0],
                   "Target": fl.split("/")[0].split("-")[1] if "-" in fl.split("/")[0] else ZIPS[zname],
                   "CaseID": info.get("Real Flight case ID"),
                   "FaultID": ";".join(str(int(v)) for v in numbers(info.get("Fault ID"))),
                   "FaultParam": " ".join(f"{v:g}" for v in numbers(info.get("Fault parameter"))),
                   "InjectionTime_s": (numbers(info.get("Fault injection time")) or [np.nan])[0],
                   "TestEndTime_s": (numbers(info.get("Test end time")) or [np.nan])[0],
                   "LogPrefix": ctrl[0].rsplit("_rfly_ctrl_lxl_0.csv", 1)[0] if ctrl else ""}
            if sc:
                t = pd.read_csv(z.open(sc[0]), usecols=["timestamp"])["timestamp"].to_numpy(dtype=float)
                row["LogStart_us"], row["LogEnd_us"] = t[0], t[-1]
            if ctrl:
                c = pd.read_csv(z.open(ctrl[0]), usecols=["timestamp", "id"])
                on = c.loc[c["id"] != IDLE]
                row["CtrlMessages"] = len(c)
                row["InjectMessages"] = len(on)
                row["InjectIDs"] = ";".join(str(int(v)) for v in sorted(on["id"].unique()))
                row["Onset_us"] = float(on["timestamp"].iloc[0]) if len(on) else np.nan
                row["LastInject_us"] = float(on["timestamp"].iloc[-1]) if len(on) else np.nan
            rows.append(row)
    return rows


def main():
    """Build the flight index of every archive and write it."""
    rows = []
    for z in ZIPS:
        rows += index_zip(z)
    d = pd.DataFrame(rows)
    d["Onset_s"] = (d["Onset_us"] - d["LogStart_us"]) / 1e6
    d["Duration_s"] = (d["LogEnd_us"] - d["LogStart_us"]) / 1e6
    d.to_csv(os.path.join(CACHE, "rfly_index.csv"), index=False, lineterminator="\n")
    print(d.groupby(["Group", "Target"]).size().to_string())
    print(d.groupby(["Group", "FaultID"]).size().to_string())
    print(d.groupby(["Group", "InjectIDs"]).size().to_string())
    print(d[["Duration_s", "Onset_s", "InjectionTime_s", "TestEndTime_s", "InjectMessages"]].describe().to_string())


if __name__ == "__main__":
    main()
