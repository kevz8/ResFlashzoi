#!/bin/bash
#SBATCH --job-name=borzoi_predict_res
#SBATCH --array=0-488
#SBATCH --gpus-per-node=1
#SBATCH --time=00:10:00
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=6
#SBATCH --output=/out/path/here/%N-%j.out
#SBATCH --account=account_name_here

source ~/kz_env/bin/activate
export TRITON_CACHE_DIR=$SCRATCH/triton_cache_res
mkdir -p $TRITON_CACHE_DIR

if [ $SLURM_ARRAY_TASK_ID -le 417 ]; then
    split="train"
    i=$((SLURM_ARRAY_TASK_ID * 100))
    out_dir="/path/to/16kb_train_raw"
else
    split="val"
    i=$(( (SLURM_ARRAY_TASK_ID - 418) * 100 ))
    out_dir="/path/to/16kb_val_raw"
fi

python sequential_pred.py $i "$split" "$out_dir"