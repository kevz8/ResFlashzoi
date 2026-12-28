# Training
This directory contains the scripts and dependencies required to train Flashzoi from scratch. The main training loop and configurations are in `flashzoi_from_scratch.py`, which is the only file you need to run to start training.

# Train model
1. Activate your environment containing all the packages from the root directory.

2. Update the path variables in `flashzoi_from_scratch.py` to match your local setup.

3. Submit a SLURM job that runs:

`python flashzoi_from_scratch.py`