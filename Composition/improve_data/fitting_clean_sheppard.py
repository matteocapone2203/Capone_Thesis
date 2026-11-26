"""
Clean fitting-half downstream test (fitting_clean_test.py, arrangements "all" and
"clean") and labeled-against-nominal contrast (diag_clean_contrast.measures) for the
rounding-noise variants of chain_sheppard.py, with the composition in use (slow-part
gain 0.5) of the same day as reference.

Outputs (new names, improve_data/results/fitclean):
  fitclean_sheppard_day<d>_rows.csv, fitclean_sheppard_day<d>_contrast.csv

Usage: python fitting_clean_sheppard.py <day>
"""
import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fitting_clean_totalclip as FT  # noqa: E402

FC = FT.FC


def sources(day):
    """Window files of the configuration in use and of the double quantization noise variants."""
    out = {"in use (gain 0.5)": FC.SOURCES["in use (gain 0.5)"].format(d=day)}
    pat = os.path.join(FC.R, "sheppard", f"sheppard_windows_*_day{day}.npz")
    for p in sorted(glob.glob(pat)):
        name = os.path.basename(p)[len("sheppard_windows_"):-len(f"_day{day}.npz")]
        out[name] = p
    return out


if __name__ == "__main__":
    day = int(sys.argv[1])
    FT.sources = sources
    # Output names of fitting_clean_totalclip.main redirected to the rounding-noise names.
    import pandas as pd
    _orig = pd.DataFrame.to_csv

    def to_csv(self, path, *a, **k):
        """Write the result table under the name of this variant."""
        if isinstance(path, str):
            path = path.replace(f"fitclean_totalclip_day{day}", f"fitclean_sheppard_day{day}")
        return _orig(self, path, *a, **k)

    pd.DataFrame.to_csv = to_csv
    FT.main(day)
