import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pyfaidx import Fasta
from borzoi_pytorch import Borzoi
from borzoi_pytorch.config_borzoi import BorzoiConfig
from npy_dataset import GEPNpyDataset

start_idx = int(sys.argv[1])
split = sys.argv[2]
out_dir = sys.argv[3]

# Configs
TOTAL_BINS = 6144
SLICE_BINS = 256
BIN_BP = 32
MODEL_INPUT_BP = 16384
FLANK_BP = 4096
BINS_BP = TOTAL_BINS * BIN_BP  # 196608 bp
SEQ_LEN = BINS_BP + 2 * FLANK_BP  # 204800 bp total
NUM_SLICES = TOTAL_BINS // SLICE_BINS  # 24
model_dir = "./model_16kb"
# out_dir = "/path/to/scratch/flashzoi_res"
os.makedirs(out_dir, exist_ok=True)
device = torch.device("cuda")

# Dataset paths
HUMAN_DATA_DIR = f"/path/to/hg38/npy_{split}/"
HUMAN_BED = f"/path/to/hg38/sequences_{split}.bed"

# Genomes
genome_human = Fasta("/path/to/hg38/hg38.fa")
chroms_human = set(pd.read_csv(HUMAN_BED, sep='\t', header=None)[0])
genome_dict_human = {chrom: genome_human[chrom] for chrom in chroms_human}

# Datasets & Loaders
dataset_human = GEPNpyDataset(
    npy_dir=HUMAN_DATA_DIR,
    bed_path=HUMAN_BED,
    seqlen=SEQ_LEN,  # Extended sequence with flanks (204800 bp)
    genome_dict=genome_dict_human
)

config = BorzoiConfig.from_pretrained(model_dir)
config.enable_mouse_head = False
config.bins_to_return=SLICE_BINS

model = Borzoi.from_pretrained(model_dir, config=config)
model.final_softplus = nn.Identity()
model.to(device)
model.eval()
print("Model loaded.")


for j in range(100):
    index = start_idx + j

    try:
        batch = dataset_human.__getitem__(int(index))
    except:
        print(f"Index {index} out of range, stopping.")
        break

    # Get one-hot encoded sequence and target labels from dataset
    inputs = torch.from_numpy(batch["x"]).to(device)  # (204800, 4)

    pred_full = np.zeros((TOTAL_BINS, 7611), dtype=np.float32)

    for i in range(NUM_SLICES):
        start_bin = i * SLICE_BINS
        end_bin = (i + 1) * SLICE_BINS

        # Calculate center of target bins (relative to the bin region)
        target_center_bin = start_bin + SLICE_BINS // 2
        target_center_bp = target_center_bin * BIN_BP

        # Center in full sequence coordinates (accounting for 4kb offset)
        center_bp_in_seq = FLANK_BP + target_center_bp
        input_start_bp = center_bp_in_seq - (MODEL_INPUT_BP // 2)
        input_end_bp = center_bp_in_seq + (MODEL_INPUT_BP // 2)

        sequence_slice = inputs[input_start_bp:input_end_bp, :].T.unsqueeze(0)  # (1, 4, 16384)

        with torch.amp.autocast('cuda', dtype=torch.float16):
            with torch.no_grad():
                outputs = model(sequence_slice, is_human=True).permute(0, 2, 1)

        pred_slice = outputs.squeeze(0).float().cpu().numpy()
        pred_full[start_bin:end_bin] = pred_slice

        print(f"Slice {i+1}/{NUM_SLICES}: bins {start_bin}-{end_bin-1} | seq bp {input_start_bp}-{input_end_bp}")

    out_path = os.path.join(out_dir, f"{index}.npy")
    np.save(out_path, pred_full)

    print(f"Saved: {out_path}")
    print(f"Shape: {pred_full.shape}\n")
