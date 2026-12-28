# About
This repository provides a pipeline to train Flashzoi or Borzoi models (with some minor adaptations) from scratch. It includes data preprocessing scripts to convert TFRecord files from the Borzoi training data into NumPy format, training scripts, and post-training benchmarking tools for analysis. It also provides the training and post-training benchmarking scripts for analysis. The pipeline is written in Python and features tutorials to help readers understand the processes.

#### Structure
```
├── data/                    # .bed files for human and mouse genomes
├── data-preprocessing/      # TFRecord to NumPy conversion scripts and data reading notebook
├── training/                # Model training scripts
└── tutorials/               # Examples on using the notebooks/scripts
```


# Installation
### Requirements
- Python 3.11, however, other versions will likely work as well
- CUDA 12.2 or compatible version (for flash-attention)
- Virtual environment (highly recommended)

### Setup
1. Clone the repository.

    `git clone https://github.com/de-Boer-Lab/borzoi_from_scratch.git`

    `cd borzoi_from_scratch`

2. Set up virtual environment. (highly recommended)

    `python -m venv flashzoi`

    `source venv/bin/activate`

3. Install core dependencies.

    `pip install -r requirements.txt`

4. Install FLash-Attention `dropout-layer-norm`. This step requires CUDA.
    ```
    # Clone flash-attention repository
    cd ~
    git clone https://github.com/Dao-AILab/flash-attention.git
    cd flash-attention

    # Install dropout-layer-norm
    cd csrc/layer_norm && pip install .
    ```


# Quick start
For instructions on running each task, please refer to the respective directories:

- [data-preprocessing](https://github.com/de-Boer-Lab/borzoi_from_scratch/tree/main/data-preprocessing) (TFRecord -> NumPy conversion, reading and validation data files)
- [training](https://github.com/de-Boer-Lab/borzoi_from_scratch/tree/main/training) (training scripts to train Flashzoi from scratch)
- benchmarking() (to be added)
