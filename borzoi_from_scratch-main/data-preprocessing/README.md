# Data Preprocessing

This directory contains the preprocessing pipeline used for converting Borzoi's TFRecord training data files to NumPy files compatible with the `GEPNpyDataset` data loader, which is used in all model training scripts. A supplemental notebook is also included for reading the data files and validating output consistency.


# Conversion
TFRecord-to-NumPy conversion is performed via SLURM jobs. We provide an example below of how we submit jobs to convert all TFRecord shards for the human genome validation split. Other methods may be viable as well.

1. In the `tfr_to_npy.py` conversion script, update the `tfrecord_file` variable to point to your TFRecord directory.

2. Create the Bash scripts.

    ###### `run_conversion.sh`
    ```
    FOLD=$1
    i=$2
    OUT_DIR=$3

    python tfr_to_npy.py $FOLD $i $OUT_DIR
    ```


    ###### `conversion_jobs.sh`
    ```
    OUT_DIR=$1

    declare -A fold_shards
    fold_shards=(
        [4]=431
    )

    for FOLD in "${!fold_shards[@]}"; do
        NUM_SHARDS=${fold_shards[$FOLD]}
        for ((i=0; i<=NUM_SHARDS; i++)); do
            sbatch run_conversion.sh $FOLD $i $OUT_DIR
        done
    done
    ```

3. To run the job, use:

    `sbatch conversion_jobs.sh /path/to/output/directory`

    ### Adapating for Train/Test Folds
    The script above can be adapted for the train and test folds by editing the `fold_shards` mapping in `conversion_jobs.sh` to reflect the shard counts for each fold.

4. In each directory (train/validation/test), rename the converted `.npy` files so that their filenames are sequential integers starting from 0, which are associated with the indices of their respective `.bed` files found in the `data` directory. Run the script with:

    `rename_asc.py /path/to/your/converted/npy_file_directory`

    After running the script, each folder will contain NumPy files named `0.npy`, `1.npy`, ..., up to the number of files minus one.