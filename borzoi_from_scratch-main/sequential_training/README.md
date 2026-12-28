# Sequential Training

This folder contains the multi-stage training pipeline for the sequential model training. It first trains a local context model on human data, then its raw logit outputs are used to train a second model for under/over estimation correction.

## Overview
**Setup**

Update the paths in the following scripts:
1. `local_context_model/local_context_model_16kb.py`
    - `checkpoint_dir`, `TRAIN_HUMAN`, `VAL_HUMAN`, `HUMAN_TRAIN_BED`, `HUMAN_VAL_BED`, `genome_human`

2. `local_context_model/sequential_pred.py`
    - `out_dir`, `HUMAN_DATA_DIR`, `HUMAN_BED`, `genome_human`

3. `secondary_model/flashzoi_from_scratch_human_sum_16kb.py`:
    - `checkpoint_dir`, `TRAIN_HUMAN_LOGITS`, `VAL_HUMAN_LOGITS`, `TRAIN_HUMAN`, `VAL_HUMAN`, `HUMAN_TRAIN_BED`, `HUMAN_VAL_BED`, `HUMAN_GENOME`

**Stage 1 — Train local context model on human data**

`local_context_model/local_context_model_16kb.py` trains a Flashzoi-based model on Borzoi's human gene expression data centered on 16384bp instead of the original 196608bp. Training only uses human data with a warmup and linear learning rate decay scheduler.

**Stage 2 — Generate raw predictions across train/val data**

`local_context_model/sequential_pred.sh` submits a SLURM job that runs the trained local context model in inference mode over the train and val splits, saving the raw pre-softplus logits. Each sequence is processed in 24 slices of 256 bins, covering the 6144 total bins.

**Stage 3 — Train second model on logit outputs**

`secondary_model/flashzoi_from_scratch_human_sum_16kb.py` trains a second Borzoi model using the raw logits saved in Stage 2 to correct for over/under estimation from the local context model.