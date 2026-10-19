"""
Convert the raw channel files of ESA-Mission1 to CSV.

Each channel is stored as a pickled pandas DataFrame, either inside a zip
archive or as a file without extension. Every such file in the channels folder
is read and written as <channel>.csv in the same folder (with header, without
the index column). Channels that already have a CSV file are skipped, so the
script can be re-run safely after an interruption, and files with any other
extension are ignored.

The channels folder is a relative path: the script must be started from the
folder that contains ESA-Mission1.
"""
import os
import zipfile
import pandas as pd
import glob

channels_dir = 'ESA-Mission1/channels'
all_files = glob.glob(os.path.join(channels_dir, 'channel_*'))

# Exclude .csv files from the target list
target_files = [f for f in all_files if not f.lower().endswith('.csv')]
print(f"Found {len(target_files)} raw archives/files to check.")

converted_count = 0
for file_path in target_files:
    base_name = os.path.splitext(os.path.basename(file_path))[0]
    ext = os.path.splitext(file_path)[1].lower()

    # Skip channels that were already converted.
    csv_path = os.path.join(channels_dir, f"{base_name}.csv")
    if os.path.exists(csv_path):
        continue

    print(f"Processing {base_name}...")
    try:
        # A zip archive is extracted first (its first member is the pickle) and the
        # extracted copy is removed after the conversion; a file without extension
        # is the pickle itself and is left in place.
        if ext == '.zip':
            with zipfile.ZipFile(file_path, 'r') as z:
                file_in_zip = z.namelist()[0]
                z.extract(file_in_zip, path=channels_dir)
            target_path = os.path.join(channels_dir, file_in_zip)
            is_temp = True
        elif ext == '':
            target_path = file_path
            is_temp = False
        else:
            continue

        df = pd.read_pickle(target_path)
        df.to_csv(csv_path, index=False, header=True)

        if is_temp:
            os.remove(target_path)

        print(f"  --> [OK] Saved {base_name}.csv")
        converted_count += 1

    # A failure on one channel is reported and does not stop the remaining ones.
    except Exception as e:
        print(f"  --> [ERROR] on {base_name}: {e}")

print(f"\nConversion complete! Created {converted_count} new CSV files.")
