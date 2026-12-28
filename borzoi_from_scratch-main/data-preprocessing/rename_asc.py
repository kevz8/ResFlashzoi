import os
import glob
import re
import argparse

'''
Script to rename .npy files in a directory to a sequential order starting from 0.npy for
compatibility with GEPNpyDataset data loader.
'''

# Parse directory containing .npy files
parser = argparse.ArgumentParser()
parser.add_argument("dir", type=str)
args = parser.parse_args()
npy_dir = args.dir

# Function to sort files in natural order
def natural_key(s):
    return [int(t) if t.isdigit() else t for t in re.split(r'(\d+)', s)]

files = sorted(glob.glob(os.path.join(npy_dir, "*.npy")), key=natural_key)

for new_idx, old_file in enumerate(files):
    new_file = os.path.join(npy_dir, f"{new_idx}.npy")
    os.rename(old_file, new_file)

print(f"Renamed {len(files)} files into 0.npy ... {len(files)-1}.npy")