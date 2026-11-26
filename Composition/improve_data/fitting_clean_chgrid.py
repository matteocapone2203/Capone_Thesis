"""
Clean fitting-half downstream test (fitting_clean_test.py, arrangements "all" and
"clean") and labeled-against-nominal contrast (diag_clean_contrast.measures) for the
composition with the channel converter grid on every window (chain_channel_grid.py) or
with the toggles on a fixed level (chain_toggle_level.py), with the composition in use
(slow-part gain 0.5) of the same day as reference.

Outputs (new names, improve_data/results/fitclean):
  fitclean_<kind>_day<d>_rows.csv, fitclean_<kind>_day<d>_contrast.csv

Usage: python fitting_clean_chgrid.py <day> <kind>   (kind: chgrid or toglvl)
"""
import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fitting_clean_totalclip as FT  # noqa: E402

FC = FT.FC
FOLDER = {"chgrid": "channel_grid", "toglvl": "toggle_level"}


def make_sources(kind):
    """Source function that lists the window files of one channel-grid variant."""
    def sources(day):
        """Window files of the configuration in use and of one channel-grid variant."""
        out = {"in use (gain 0.5)": FC.SOURCES["in use (gain 0.5)"].format(d=day)}
        pat = os.path.join(FC.R, FOLDER[kind], f"{kind}_windows_*_day{day}.npz")
        for p in sorted(glob.glob(pat)):
            name = os.path.basename(p)[len(f"{kind}_windows_"):-len(f"_day{day}.npz")]
            out[name] = p
        return out
    return sources


if __name__ == "__main__":
    day, kind = int(sys.argv[1]), sys.argv[2]
    FT.sources = make_sources(kind)
    # Output names of fitting_clean_totalclip.main redirected to the names of this measure.
    import pandas as pd
    _orig = pd.DataFrame.to_csv

    def to_csv(self, path, *a, **k):
        """Write the result table under the name of this variant."""
        if isinstance(path, str):
            path = path.replace(f"fitclean_totalclip_day{day}", f"fitclean_{kind}_day{day}")
        return _orig(self, path, *a, **k)

    pd.DataFrame.to_csv = to_csv
    FT.main(day)
