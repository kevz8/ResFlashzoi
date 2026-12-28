import os
import argparse
import numpy as np
import tensorflow as tf

'''
Script to convert TFRecord (.tfr) files to NumPy (.npy) files for
compatibility with GEPNpyDataset data loader.

Inputs: Fold number, shard number, and output directory to save .npy files
Outputs: .npy files saved in the specified output directory
'''

# Inputs
parser = argparse.ArgumentParser()
parser.add_argument("fold", type=int)
parser.add_argument("shard", type=int)
parser.add_argument("out_dir", type=str)
args = parser.parse_args()
fold = args.fold
num = args.shard
out_dir = args.out_dir

# Configs
tfrecord_file = f"/path/to/tfrecord/folder/fold{fold}-{num}.tfr"

os.makedirs(out_dir, exist_ok=True)

feature_map = {
    "target": tf.io.FixedLenFeature([], tf.string),
}

dataset = tf.data.TFRecordDataset(tfrecord_file, compression_type="ZLIB")

prefix = os.path.basename(tfrecord_file).replace(".tfr", "")
counter = 0

# Iterate through records and save targets as .npy files
for raw_record in dataset:
    parsed = tf.io.parse_single_example(raw_record, feature_map)
    target = tf.io.decode_raw(parsed["target"], tf.float16).numpy()
    target = np.reshape(target, (6144, -1))

    np.save(
        os.path.join(out_dir, f"{prefix}-{counter}.npy"),
        target
    )
    counter += 1

print(f"Saved {counter} records from {prefix}")