import torch

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.benchmark = True
import torch.nn as nn
from borzoi_pytorch import Borzoi
import tqdm
from modeling.pytorch_borzoi_utils import (
    poisson_multinomial_torch,
    add_flashzoi_weight_decay,
)
from accelerate import Accelerator
from torch.utils.data import DataLoader
from npy_dataset import GEPNpyDataset
from pyfaidx import Fasta
import pandas as pd
from torch.optim.lr_scheduler import SequentialLR, LinearLR
from borzoi_pytorch.config_borzoi import BorzoiConfig
import os


if __name__ == "__main__":
    accelerator = Accelerator(log_with="wandb", mixed_precision="fp16", step_scheduler_with_optimizer=False)
    batch_size_per_gpu = 2
    num_steps = 1_000_000
    eval_every_n = 10000
    save_every_n = 10000
    clip_global_norm = 0.2
    weight_decay = 1e-8
    weight_decay_transformer = 2e-8
    lr = 1e-4
    warmup_steps = 20000
    seq_len = 524288
    run_name = "flashzoi_from_scratch"
    checkpoint_dir = "/home/kzhai01/scratch/flashzoi_scratch"
    os.makedirs(checkpoint_dir, exist_ok=True)

    patience = 30
    best_val_loss = float("inf")
    plateau_counter = 0

    # Paths
    TRAIN_HUMAN = "/home/kzhai01/scratch/hg38/npy_train/"
    VAL_HUMAN = "/home/kzhai01/scratch/hg38/npy_val/"
    HUMAN_TRAIN_BED = "/home/kzhai01/scratch/hg38/sequences_train.bed"
    HUMAN_VAL_BED = "/home/kzhai01/scratch/hg38/sequences_val.bed"
    HUMAN_GENOME = "/home/kzhai01/scratch/hg38/hg38.fa"

    TRAIN_MOUSE = "/home/kzhai01/scratch/mm10/npy_train/"
    VAL_MOUSE = "/home/kzhai01/scratch/mm10/npy_val/"
    MOUSE_TRAIN_BED = "/home/kzhai01/scratch/mm10/sequences_train.bed"
    MOUSE_VAL_BED = "/home/kzhai01/scratch/mm10/sequences_val.bed"
    MOUSE_GENOME = "/home/kzhai01/scratch/mm10/mm10.fa"

    # Genomes
    genome_human = Fasta(HUMAN_GENOME)
    chroms_human_train = set(pd.read_csv(HUMAN_TRAIN_BED, sep='\t', header=None)[0])
    genome_dict_human_train = {chrom: genome_human[chrom] for chrom in chroms_human_train}

    chroms_human_val = set(pd.read_csv(HUMAN_VAL_BED, sep='\t', header=None)[0])
    genome_dict_human_val = {chrom: genome_human[chrom] for chrom in chroms_human_val}

    genome_mouse = Fasta(MOUSE_GENOME)
    chroms_mouse_train = set(pd.read_csv(MOUSE_TRAIN_BED, sep='\t', header=None)[0])
    genome_dict_mouse_train = {chrom: genome_mouse[chrom] for chrom in chroms_mouse_train}

    chroms_mouse_val = set(pd.read_csv(MOUSE_VAL_BED, sep='\t', header=None)[0])
    genome_dict_mouse_val = {chrom: genome_mouse[chrom] for chrom in chroms_mouse_val}

    # Loaders
    train_dataset_human = GEPNpyDataset(
        npy_dir=TRAIN_HUMAN,
        bed_path=HUMAN_TRAIN_BED,
        seqlen=seq_len,
        genome_dict=genome_dict_human_train,
        shift_aug=True,
        rc_aug=True
    )
    train_loader_human = DataLoader(train_dataset_human, batch_size=batch_size_per_gpu, shuffle=True)

    train_dataset_mouse = GEPNpyDataset(
        npy_dir=TRAIN_MOUSE,
        bed_path=MOUSE_TRAIN_BED,
        seqlen=seq_len,
        genome_dict=genome_dict_mouse_train,
        shift_aug=True,
        rc_aug=True
    )
    train_loader_mouse = DataLoader(train_dataset_mouse, batch_size=batch_size_per_gpu, shuffle=True)

    val_dataset_human = GEPNpyDataset(
        npy_dir=VAL_HUMAN,
        bed_path=HUMAN_VAL_BED,
        seqlen=seq_len,
        genome_dict=genome_dict_human_val,
        shift_aug=False,
        rc_aug=False
    )

    val_dataset_mouse = GEPNpyDataset(
        npy_dir=VAL_MOUSE,
        bed_path=MOUSE_VAL_BED,
        seqlen=seq_len,
        genome_dict=genome_dict_mouse_val,
        shift_aug=False,
        rc_aug=False
    )

    val_loader_human = DataLoader(val_dataset_human, batch_size=batch_size_per_gpu, shuffle=False)

    loss_fn = poisson_multinomial_torch

    # Model, optimizer, scheduler initialization
    config = BorzoiConfig.from_pretrained("johahi/flashzoi-replicate-0")
    flashzoi = Borzoi(config)
    flashzoi.train()

    parameters = add_flashzoi_weight_decay(
        flashzoi,
        accelerator,
        weight_decay=weight_decay,
        weight_decay_transformer=weight_decay_transformer,
    )

    optimizer = torch.optim.AdamW(parameters, lr=lr)

    def warmup(current_step: int):
        if current_step < warmup_steps:
            return float(current_step / warmup_steps)
        else:
            return 1.0

    warmup_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=warmup)

    train_scheduler = LinearLR(
        optimizer,
        start_factor=1.0,
        end_factor=0.01,
        total_iters=num_steps - warmup_steps
    )

    scheduler = SequentialLR(
        optimizer, [warmup_scheduler, train_scheduler], [warmup_steps]
    )

    flashzoi = nn.SyncBatchNorm.convert_sync_batchnorm(flashzoi)

    flashzoi, optimizer, scheduler, train_loader_human, train_loader_mouse, val_loader_human = accelerator.prepare(flashzoi, optimizer, scheduler, train_loader_human, train_loader_mouse, val_loader_human)
    device = accelerator.device
    
    def count_parameters(model):
        return sum(p.numel() for p in model.parameters() if p.requires_grad)

    accelerator.print("Trainable params: ", count_parameters(flashzoi))

    train_iterator_human = iter(train_loader_human)
    train_iterator_mouse = iter(train_loader_mouse)

    accelerator.init_trackers(
        "flashzoi", init_kwargs={"wandb": {"name": f"{run_name}"}}
    )

    def evaluate(accelerator, model, val_loader_h):
        model.eval()
        total_loss_h = torch.tensor(0.0, device=device)
        count_h = torch.tensor(0.0, device=device)

        sum_cov = torch.zeros(7611, device=device)
        sum_o_var = torch.zeros(7611, device=device)
        sum_y_var = torch.zeros(7611, device=device)
        with torch.no_grad():
            for batch in val_loader_h:
                inputs = batch["x"].to(device).permute(0, 2, 1)
                targets = batch["labels"].to(device)
                with accelerator.autocast():
                    outputs = model(inputs, is_human=True).permute(0, 2, 1)

                targets = targets.to(torch.float32)
                loss = poisson_multinomial_torch(outputs, targets)
                total_loss_h += loss * inputs.size(0)
                count_h += inputs.size(0)

                o_mean = outputs.mean(dim=1, keepdim=True)   # mean over bins
                y_mean = targets.mean(dim=1, keepdim=True)

                cov = ((outputs - o_mean) * (targets - y_mean)).sum(dim=1)  # sum over bins, shape (B, tracks)
                o_var = ((outputs - o_mean) ** 2).sum(dim=1)                 # sum of squares over bins
                y_var = ((targets - y_mean) ** 2).sum(dim=1)

                sum_cov += cov.sum(dim=0)
                sum_o_var += o_var.sum(dim=0)
                sum_y_var += y_var.sum(dim=0)

        total_loss_h = accelerator.reduce(total_loss_h)
        count_h = accelerator.reduce(count_h)
        avg_loss = (total_loss_h / count_h).item()

        sum_cov = accelerator.reduce(sum_cov)
        sum_o_var = accelerator.reduce(sum_o_var)
        sum_y_var = accelerator.reduce(sum_y_var)

        pearson_per_track = sum_cov / (torch.sqrt(sum_o_var * sum_y_var) + 1e-8)
        mean_pearson = pearson_per_track.mean().item()

        return avg_loss, mean_pearson

    # Training loop
    for i in tqdm.tqdm(range(num_steps)):
        optimizer.zero_grad()
        # do step with human
        try:
            batch = next(train_iterator_human)
        except StopIteration:
            train_iterator_human = iter(train_loader_human)
            batch = next(train_iterator_human)
        inputs = batch["x"].to(device).permute(0, 2, 1)
        targets = batch["labels"].to(device)

        with accelerator.autocast():
            outputs = flashzoi(inputs, is_human=True).permute(0, 2, 1)
        targets = targets.to(torch.float32)
        loss = loss_fn(outputs, targets)
        accelerator.log(
            {"loss_human": loss},
        )
        accelerator.backward(loss)
        accelerator.clip_grad_norm_(flashzoi.parameters(), clip_global_norm)
        optimizer.step()
        scheduler.step()

        optimizer.zero_grad()
        # do step with mouse
        try:
            batch = next(train_iterator_mouse)
        except StopIteration:
            train_iterator_mouse = iter(train_loader_mouse)
            batch = next(train_iterator_mouse)
        inputs = batch["x"].to(device).permute(0, 2, 1)
        targets = batch["labels"].to(device)

        with accelerator.autocast():
            outputs = flashzoi(inputs, is_human=False).permute(0, 2, 1)
        targets = targets.to(torch.float32)
        loss = loss_fn(outputs, targets)
        accelerator.log(
            {"loss_mouse": loss},
        )
        accelerator.backward(loss)
        accelerator.clip_grad_norm_(flashzoi.parameters(), clip_global_norm)
        optimizer.step()
        scheduler.step()

        # eval on human if neccessary
        accelerator.log({"lr": scheduler.get_last_lr()[-1]})
        if i % eval_every_n == 0 and i != 0:
            val_loss, mean_pearson = evaluate(accelerator,flashzoi,val_loader_human)
            accelerator.log(
                {"val_loss": val_loss,
                "mean_pearson": mean_pearson},
            )
            accelerator.print(f"Step {i} | val_loss (human avg): {val_loss:.6f}")
            accelerator.print(f"Step {i} | mean_pearson (human avg): {mean_pearson:.4f}")
            flashzoi.train()

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                plateau_counter = 0
            else:
                plateau_counter += 1
                if plateau_counter >= patience:
                    accelerator.print(f"No improvement for {patience} steps, stopping training.")
                    break
        
        if i % save_every_n == 0:
            accelerator.save_state(output_dir=f"{checkpoint_dir}/step_{i}_{run_name}")

    accelerator.end_training()