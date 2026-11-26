"""
Clean fitting-half downstream test and labeled-against-nominal contrast (as in
fitting_clean_chgain.py) for the phase-preserving residual of the periodic source
windows (chain_phase_periodic.py), with the composition in use before the toggle level
and the composition with the toggles on a fixed level of the same day as references.

Outputs (new names, improve_data/results/fitclean):
  fitclean_phper_day<d>_rows.csv, fitclean_phper_day<d>_contrast.csv

Usage: python fitting_clean_phper.py <day>
"""
import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fitting_clean_totalclip as FT  # noqa: E402

FC = FT.FC


def sources(day):
    """Window files of the configuration in use, of the toggle level and of the periodic variants."""
    out = {"in use (gain 0.5)": FC.SOURCES["in use (gain 0.5)"].format(d=day),
           "toggle level": os.path.join(FC.R, "toggle_level", f"toglvl_windows_toglvl201_flat050_day{day}.npz")}
    for p in sorted(glob.glob(os.path.join(FC.R, "phase_periodic", f"phper_windows_*_day{day}.npz"))):
        out[os.path.basename(p)[len("phper_windows_"):-len(f"_day{day}.npz")]] = p
    return out


if __name__ == "__main__":
    day = int(sys.argv[1])
    FT.sources = sources
    import pandas as pd
    _orig = pd.DataFrame.to_csv

    def to_csv(self, path, *a, **k):
        """Write the result table under the name of this variant."""
        if isinstance(path, str):
            path = path.replace(f"fitclean_totalclip_day{day}", f"fitclean_phper_day{day}")
        return _orig(self, path, *a, **k)

    pd.DataFrame.to_csv = to_csv
    FT.main(day)
