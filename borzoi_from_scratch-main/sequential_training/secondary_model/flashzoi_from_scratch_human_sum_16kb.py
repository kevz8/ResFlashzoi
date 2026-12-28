import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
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
from npy_dataset_logits import GEPNpyDataset
from pyfaidx import Fasta
import pandas as pd
from torch.optim.lr_scheduler import SequentialLR, LinearLR, LambdaLR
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
    lr = 3e-5
    seq_len = 524288
    warmup_steps = 20000
    run_name = "flashzoi_scratch_human_logits_16kb"
    checkpoint_dir = "/path/to/saved/checkpoints/flashzoi_scratch_human_logits_16kb"
    os.makedirs(checkpoint_dir, exist_ok=True)

    patience = 30
    best_val_loss = float("inf")
    plateau_counter = 0

    # Paths
    TRAIN_HUMAN_LOGITS = "/path/to/data/16kb_train_raw/"
    VAL_HUMAN_LOGITS = "/path/to/data/16kb_val_raw/"
    TRAIN_HUMAN = "/path/to/data/npy_train/"
    VAL_HUMAN = "/path/to/data/npy_val/"
    HUMAN_TRAIN_BED = "/path/to/sequences_train.bed"
    HUMAN_VAL_BED = "/path/to/sequences_val.bed"
    HUMAN_GENOME = "/path/to/hg38.fa"


    # Genomes
    genome_human = Fasta(HUMAN_GENOME)
    chroms_human_train = set(pd.read_csv(HUMAN_TRAIN_BED, sep='\t', header=None)[0])
    genome_dict_human_train = {chrom: genome_human[chrom] for chrom in chroms_human_train}

    chroms_human_val = set(pd.read_csv(HUMAN_VAL_BED, sep='\t', header=None)[0])
    genome_dict_human_val = {chrom: genome_human[chrom] for chrom in chroms_human_val}

    # Loaders
    train_dataset_human = GEPNpyDataset(
        npy_dir=TRAIN_HUMAN_LOGITS,
        npy_dir_labels=TRAIN_HUMAN,
        bed_path=HUMAN_TRAIN_BED,
        seqlen=seq_len,
        genome_dict=genome_dict_human_train,
        shift_aug=True,
        rc_aug=True
    )
    train_loader_human = DataLoader(train_dataset_human, batch_size=batch_size_per_gpu, shuffle=True)

    val_dataset_human = GEPNpyDataset(
        npy_dir=VAL_HUMAN_LOGITS,
        npy_dir_labels=VAL_HUMAN,
        bed_path=HUMAN_VAL_BED,
        seqlen=seq_len,
        genome_dict=genome_dict_human_val,
        shift_aug=False,
        rc_aug=False
    )

    val_loader_human = DataLoader(val_dataset_human, batch_size=batch_size_per_gpu, shuffle=False)

    # Model, optimizer, scheduler
    config = BorzoiConfig.from_pretrained("johahi/flashzoi-replicate-0")
    config.enable_mouse_head = False
    flashzoi = Borzoi(config)
    flashzoi.final_softplus = nn.Identity()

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

    # warmup_scheduler = LambdaLR(optimizer, lr_lambda=warmup)

    # train_scheduler = LinearLR(
    #     optimizer,
    #     start_factor=1.0,
    #     end_factor=0.01,
    #     total_iters=num_steps - warmup_steps
    # )

    # scheduler = SequentialLR(
    #     optimizer, [warmup_scheduler, train_scheduler], [warmup_steps]
    # )

    scheduler = LambdaLR(optimizer, lr_lambda=warmup)
    loss_fn = poisson_multinomial_torch

    flashzoi = nn.SyncBatchNorm.convert_sync_batchnorm(flashzoi)
    flashzoi.train()

    flashzoi, optimizer, scheduler, train_loader_human = accelerator.prepare(flashzoi, optimizer, scheduler, train_loader_human)
    device = accelerator.device
    
    train_iterator_human = iter(train_loader_human)

    def count_parameters(model):
        return sum(p.numel() for p in model.parameters() if p.requires_grad)

    accelerator.print("Trainable params: ", count_parameters(flashzoi))

    # os.environ["WANDB_DIR"] = "~/scratch/"
    accelerator.init_trackers(
        "flashzoi", init_kwargs={"wandb": {"name": f"{run_name}"}}
    )

    def evaluate(accelerator, model, val_loader_h):
        model.eval()
        total_loss_h = 0.0
        count_h = 0

        sum_cov = torch.zeros(7611, device=device)
        sum_o_var = torch.zeros(7611, device=device)
        sum_y_var = torch.zeros(7611, device=device)
        with torch.no_grad():
            for batch in val_loader_h:
                inputs = batch["x"].to(device).permute(0, 2, 1)
                logits_local = batch["logits"].to(device).permute(0, 2, 1)
                targets = batch["labels"].to(device)
                with accelerator.autocast():
                    x_prime = model(inputs, is_human=True)
                outputs = nn.functional.softplus(logits_local + x_prime).permute(0, 2, 1)

                targets = targets.to(torch.float32)
                loss = poisson_multinomial_torch(outputs, targets)
                total_loss_h += loss.item() * inputs.size(0)
                count_h += inputs.size(0)

                o_mean = outputs.mean(dim=1, keepdim=True)   # mean over bins
                y_mean = targets.mean(dim=1, keepdim=True)

                cov = ((outputs - o_mean) * (targets - y_mean)).sum(dim=1)  # sum over bins, shape (B, tracks)
                o_var = ((outputs - o_mean) ** 2).sum(dim=1)                 # sum of squares over bins
                y_var = ((targets - y_mean) ** 2).sum(dim=1)

                sum_cov += cov.sum(dim=0)   # sum over batch
                sum_o_var += o_var.sum(dim=0)
                sum_y_var += y_var.sum(dim=0)

        pearson_per_track = sum_cov / (torch.sqrt(sum_o_var * sum_y_var) + 1e-8)  # (tracks,)
        mean_pearson = pearson_per_track.mean().item()

        avg_loss = total_loss_h / count_h

        accelerator.log(
            {"val_loss": avg_loss,
            "mean_pearson": mean_pearson},
        )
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
        logits_local = batch["logits"].to(device).permute(0, 2, 1)
        targets = batch["labels"].to(device)

        with accelerator.autocast():
            x_prime = flashzoi(inputs, is_human=True)
        outputs = nn.functional.softplus(logits_local + x_prime).permute(0, 2, 1)
        targets = targets.to(torch.float32)
        loss = loss_fn(outputs, targets)

        accelerator.backward(loss)
        accelerator.clip_grad_norm_(flashzoi.parameters(), clip_global_norm)
        optimizer.step()
        scheduler.step()


        # eval on human if neccessary
        accelerator.log({"lr": scheduler.get_last_lr()[-1]})
        if i % eval_every_n == 0 and i != 0:
            val_loss, mean_pearson = evaluate(accelerator,flashzoi,val_loader_human)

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