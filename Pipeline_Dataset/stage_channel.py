"""
Stage one ESA channel archive as two NumPy files that MATLAB can read.

usage: stage_channel.py <channel zip archive> <output folder>

The archive contains a pickled pandas DataFrame indexed by timestamp. The
script writes, in the output folder, <channel>_signal.npy (the last column of
the DataFrame as float64) and <channel>_time.npy (the timestamps as seconds
since the POSIX epoch), and prints the channel name, the number of rows and the
number of undefined (NaN) samples. The extracted pickle is removed once read.
The MATLAB pipeline scripts call it through a system command because a pickle
cannot be opened from MATLAB directly.
"""
import os
import re
import sys
import zipfile

import numpy as np
import pandas as pd


def to_numeric_signal(series):
    """Return the channel values as a float64 array; categorical labels of the form 'value_<k>' become the number k, and any other labels the order of their first appearance."""
    # Float channels are cast losslessly to float64. Categorical channels are
    # stored as strings such as "value_3"; they are mapped to their integer code.
    if pd.api.types.is_numeric_dtype(series):
        return series.to_numpy(dtype=np.float64)
    # Factorize first so that the string parsing runs on the few unique labels
    # instead of on every row (memory-friendly for 15M-row channels).
    codes, uniques = pd.factorize(series)
    labels = pd.Series(uniques).astype(str)
    digits = labels.str.extract(r'(\d+)\s*$', expand=False)
    # If every label ends with a number, that number is the value; otherwise the
    # factorize code is used. Missing entries (code -1) stay NaN.
    if digits.notna().all():
        lut = digits.to_numpy(dtype=np.float64)
    else:
        lut = np.arange(len(uniques), dtype=np.float64)
    out = np.full(len(codes), np.nan, dtype=np.float64)
    valid = codes >= 0
    out[valid] = lut[codes[valid]]
    return out


def main(zip_path, out_dir):
    """Extract the channel pickle from zip_path, convert it, and save the signal and time arrays in out_dir."""
    os.makedirs(out_dir, exist_ok=True)
    channel = os.path.splitext(os.path.basename(zip_path))[0]
    with zipfile.ZipFile(zip_path, 'r') as z:
        member = z.namelist()[0]
        z.extract(member, out_dir)
    pickle_path = os.path.join(out_dir, member)
    # The extracted pickle is deleted even if reading it fails.
    try:
        df = pd.read_pickle(pickle_path)
    finally:
        os.remove(pickle_path)
    index = pd.DatetimeIndex(df.index)
    # The telemetry value is the last column of the DataFrame.
    signal = to_numeric_signal(df.iloc[:, -1])
    del df
    np.save(os.path.join(out_dir, channel + '_signal.npy'), signal)
    n_rows = len(signal)
    n_nan = int(np.isnan(signal).sum())
    del signal
    # Integer timestamps are expressed in the unit of the index (ns, us, ms or s,
    # depending on the pandas version); the divisor converts them to seconds.
    seconds = index.asi8.astype(np.float64) / {'ns': 1e9, 'us': 1e6, 'ms': 1e3, 's': 1.0}[np.datetime_data(index.dtype)[0]]
    np.save(os.path.join(out_dir, channel + '_time.npy'), seconds)
    print('%s rows=%d nan=%d' % (channel, n_rows, n_nan))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
