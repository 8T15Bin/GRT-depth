#!/usr/bin/env python3
"""
GRT Model Training for 3D Occupancy Mapping

This script trains the GRT-Small model for 3D occupancy prediction from radar data.
- Model: GRTSmall from grt_model.py
- Input: Radar spectrum [B, 64, 8, 2, 256, 2] (doppler, azimuth, elevation, range, channels)
- Output: 3D occupancy grid [B, 64, 128, 64] (elevation, azimuth, range)
- Loss: Occupancy BCE with range weighting and class balancing
- Supports AMP, DDP, and gradient accumulation via HuggingFace Accelerate
"""

import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
from torchmetrics.image import StructuralSimilarityIndexMeasure
from tqdm import tqdm
from datetime import datetime
import matplotlib.pyplot as plt
import numpy as np
import argparse
import yaml
import wandb
from accelerate import Accelerator
from accelerate.utils import set_seed

from grt_model import GRTSmall
from dataloader import create_dataloaders
from augmentations import (
    translate_radar,
    resize_depth,
    quantize_depth_to_occupancy,
    dequantize_depth,
)
from loss import OccupancyLoss


def save_visualization(
    depth_pred,
    depth_gt,
    save_path,
    num_samples=4,
):
    """
    Save visualization of predicted vs ground truth depth maps.

    Args:
        depth_pred: [B, 1, 64, 128] predicted depth (dequantized from occupancy)
        depth_gt: [B, 1, 64, 128] ground truth depth (resized)
        save_path: Path to save the visualization
        num_samples: Number of samples to visualize
    """
    num_samples = min(num_samples, depth_pred.shape[0])

    fig, axes = plt.subplots(num_samples, 2, figsize=(10, 5 * num_samples))
    if num_samples == 1:
        axes = axes[None, :]

    for i in range(num_samples):
        # Ground truth depth (resized to 64x128)
        ax = axes[i, 0]
        im = ax.imshow(depth_gt[i, 0].cpu().numpy(), cmap="viridis", vmin=0, vmax=1)
        ax.set_title(f"Sample {i+1}: GT Depth (64×128)")
        ax.axis("off")
        plt.colorbar(im, ax=ax, fraction=0.046)

        # Predicted depth (dequantized from occupancy)
        ax = axes[i, 1]
        im = ax.imshow(depth_pred[i, 0].cpu().numpy(), cmap="viridis", vmin=0, vmax=1)
        ax.set_title(f"Sample {i+1}: Predicted Depth (64×128)")
        ax.axis("off")
        plt.colorbar(im, ax=ax, fraction=0.046)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def train_epoch(model, train_loader, criterion, optimizer, accelerator, config):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    num_batches = 0

    progress_bar = tqdm(
        train_loader, desc="Training", disable=not accelerator.is_local_main_process
    )

    for batch_idx, batch in enumerate(progress_bar):
        # Extract data from batch
        rsp_data = batch["radar_spectrum"]  # [B, 64, 8, 2, 256, 2]
        depth_data = batch["lidar_depth"]  # [B, 1, 128, 256]

        # Apply radar augmentation
        rsp_data = translate_radar(rsp_data)

        # Convert depth to 3D occupancy grid
        # Step 1: Resize depth map from [B, 1, 128, 256] to [B, 1, 64, 128]
        depth_resized = resize_depth(
            depth_data, target_elevation=64, target_azimuth=128
        )  # [B, 1, 64, 128]
        # Step 2: Quantize to 3D occupancy grid [B, 64, 128, 64]
        occupancy_gt = quantize_depth_to_occupancy(depth_resized, num_range_bins=64)

        # Forward pass
        with accelerator.autocast():
            occupancy_pred = model(rsp_data)  # [B, 64, 128, 64]

            # Compute loss
            loss = criterion(occupancy_pred, occupancy_gt)

        # Backward pass
        accelerator.backward(loss)

        # Gradient clipping
        if config["training"]["max_grad_norm"] is not None:
            accelerator.clip_grad_norm_(
                model.parameters(), config["training"]["max_grad_norm"]
            )

        # Optimizer step
        optimizer.step()
        optimizer.zero_grad()

        # Update metrics
        total_loss += loss.item()
        num_batches += 1

        # Update progress bar
        progress_bar.set_postfix({"loss": loss.item()})

    avg_loss = total_loss / num_batches
    return avg_loss


@torch.no_grad()
def evaluate(
    model,
    data_loader,
    criterion,
    accelerator,
    epoch,
    save_dir,
    split_name="val",
):
    """Evaluate the model on validation or test set."""
    model.eval()
    total_loss = 0
    total_lpips = 0
    total_mae = 0
    total_ssim = 0
    num_batches = 0

    # Initialize metrics
    lpips_metric = LearnedPerceptualImagePatchSimilarity(net_type="vgg", normalize=True)
    lpips_metric = lpips_metric.to(accelerator.device)

    ssim_metric = StructuralSimilarityIndexMeasure(data_range=1.0)
    ssim_metric = ssim_metric.to(accelerator.device)

    # For visualization
    vis_depth_pred = None
    vis_depth_gt_resized = None

    progress_bar = tqdm(
        data_loader,
        desc=f"Evaluating ({split_name})",
        disable=not accelerator.is_local_main_process,
    )

    for batch_idx, batch in enumerate(progress_bar):
        # Extract data from batch
        rsp_data = batch["radar_spectrum"]  # [B, 64, 8, 2, 256, 2]
        depth_data = batch["lidar_depth"]  # [B, 1, 128, 256]

        # Apply radar augmentation
        rsp_data = translate_radar(rsp_data)

        # Convert depth to 3D occupancy grid
        # Step 1: Resize depth map from [B, 1, 128, 256] to [B, 1, 64, 128]
        depth_resized = resize_depth(
            depth_data, target_elevation=64, target_azimuth=128
        )  # [B, 1, 64, 128]
        # Step 2: Quantize to 3D occupancy grid [B, 64, 128, 64]
        occupancy_gt = quantize_depth_to_occupancy(depth_resized, num_range_bins=64)

        # Forward pass
        occupancy_pred = model(rsp_data)  # [B, 64, 128, 64]

        # Compute loss
        loss = criterion(occupancy_pred, occupancy_gt)

        # Dequantize predicted occupancy to depth for metrics computation
        depth_pred = dequantize_depth(occupancy_pred)  # [B, 1, 64, 128]
        depth_gt = depth_resized.unsqueeze(1)  # [B, 1, 64, 128]

        # Compute MAE (L1 loss)
        mae_value = F.l1_loss(depth_pred, depth_gt)

        # Convert single-channel depth to 3-channel for LPIPS and SSIM (expect 3 channels)
        depth_pred_3ch = depth_pred.repeat(1, 3, 1, 1)  # [B, 3, 64, 128]
        depth_gt_3ch = depth_gt.repeat(1, 3, 1, 1)  # [B, 3, 64, 128]

        # Compute LPIPS (expects values in [0, 1] range, which our depths already are)
        lpips_value = lpips_metric(depth_pred_3ch, depth_gt_3ch)

        # Compute SSIM (expects values in [0, 1] range)
        ssim_value = ssim_metric(depth_pred_3ch, depth_gt_3ch)

        # Update metrics
        total_loss += loss.item()
        total_lpips += lpips_value.item()
        total_mae += mae_value.item()
        total_ssim += ssim_value.item()
        num_batches += 1

        # Save first batch for visualization
        if batch_idx == 0 and accelerator.is_local_main_process:
            # Store for visualization
            vis_depth_pred = depth_pred
            vis_depth_gt_resized = depth_gt

        progress_bar.set_postfix(
            {
                "loss": loss.item(),
                "mae": mae_value.item(),
                "lpips": lpips_value.item(),
                "ssim": ssim_value.item(),
            }
        )

    avg_loss = total_loss / num_batches
    avg_lpips = total_lpips / num_batches
    avg_mae = total_mae / num_batches
    avg_ssim = total_ssim / num_batches

    # Generate visualization
    if accelerator.is_local_main_process and vis_depth_pred is not None:
        vis_path = os.path.join(save_dir, f"epoch_{epoch:03d}_{split_name}.png")
        save_visualization(
            vis_depth_pred,
            vis_depth_gt_resized,
            vis_path,
            num_samples=4,
        )

    return avg_loss, avg_lpips, avg_mae, avg_ssim


def main():
    parser = argparse.ArgumentParser(
        description="Train GRT model for 3D occupancy mapping"
    )
    parser.add_argument(
        "--config", type=str, default="config.yaml", help="Path to config file"
    )
    parser.add_argument(
        "--resume", type=str, default=None, help="Path to checkpoint to resume from"
    )
    args = parser.parse_args()

    # Load config
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    # Initialize accelerator
    accelerator = Accelerator(
        mixed_precision=config["training"].get("mixed_precision", "fp16"),
        gradient_accumulation_steps=config["training"].get(
            "gradient_accumulation_steps", 1
        ),
    )

    # Set seed for reproducibility
    set_seed(config["training"].get("seed", 42))

    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = os.path.join(config["paths"]["output_dir"], f"run_{timestamp}")
    if accelerator.is_local_main_process:
        os.makedirs(save_dir, exist_ok=True)
        os.makedirs(os.path.join(save_dir, "checkpoints"), exist_ok=True)
        os.makedirs(os.path.join(save_dir, "visualizations"), exist_ok=True)

    # Initialize wandb
    if accelerator.is_local_main_process and config["logging"].get("use_wandb", False):
        # Login with API key if provided
        if "key" in config["logging"]:
            wandb.login(key=config["logging"]["key"])

        wandb.init(
            project=config["logging"]["wandb_project"],
            name=f"grt_small_{timestamp}",
            config=config,
        )

    # Create model
    accelerator.print("Creating GRT-Small model...")
    model = GRTSmall()

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    accelerator.print(f"Total parameters: {total_params:,}")
    accelerator.print(f"Trainable parameters: {trainable_params:,}")

    # Create dataloaders
    accelerator.print("Creating dataloaders...")
    train_loader, val_loader, test_loader = create_dataloaders(
        data_root=config["paths"]["data_root"],
        batch_size=config["training"]["batch_size"],
        num_workers=config["training"]["num_workers"],
        skip=config["data"].get("frame_skip", 1),
    )

    # Create loss function
    criterion = OccupancyLoss(
        range_weighted=config["loss"].get("range_weighted", True),
        positive_weight=config["loss"].get("positive_weight", 64.0),
        focal_loss_gamma=config["loss"].get("focal_loss_gamma", 0.0),
        reduction="mean",
    )

    # Create optimizer
    optimizer = AdamW(
        model.parameters(),
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
        betas=(0.9, 0.999),
        eps=1e-8,
    )

    # Create scheduler
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    # Prepare for distributed training
    model, optimizer, criterion, train_loader, val_loader, test_loader, scheduler = (
        accelerator.prepare(
            model,
            optimizer,
            criterion,
            train_loader,
            val_loader,
            test_loader,
            scheduler,
        )
    )

    # Resume from checkpoint if specified
    start_epoch = 0
    if args.resume:
        accelerator.print(f"Resuming from checkpoint: {args.resume}")
        checkpoint = torch.load(args.resume, map_location="cpu")
        accelerator.unwrap_model(model).load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        accelerator.print(f"Resumed from epoch {start_epoch}")

    # Training loop
    accelerator.print(f"\n{'='*80}")
    accelerator.print(f"Starting training from epoch {start_epoch}")
    accelerator.print(f"{'='*80}\n")

    best_val_loss = float("inf")

    for epoch in range(start_epoch, config["training"]["epochs"]):
        accelerator.print(f"\nEpoch {epoch+1}/{config['training']['epochs']}")
        accelerator.print(f"{'-'*80}")

        # Train
        train_loss = train_epoch(
            model, train_loader, criterion, optimizer, accelerator, config
        )

        # Validate
        val_loss, val_lpips, val_mae, val_ssim = evaluate(
            model,
            val_loader,
            criterion,
            accelerator,
            epoch,
            os.path.join(save_dir, "visualizations"),
            split_name="val",
        )

        # Evaluate on test set
        test_loss, test_lpips, test_mae, test_ssim = evaluate(
            model,
            test_loader,
            criterion,
            accelerator,
            epoch,
            os.path.join(save_dir, "visualizations"),
            split_name="test",
        )

        # Step scheduler with validation loss
        scheduler.step(val_loss)

        # Log metrics
        if accelerator.is_local_main_process:
            accelerator.print(f"Train Loss: {train_loss:.6f}")
            accelerator.print(
                f"Val - Loss: {val_loss:.6f} | MAE: {val_mae:.6f} | "
                f"LPIPS: {val_lpips:.6f} | SSIM: {val_ssim:.4f}"
            )
            accelerator.print(
                f"Test - Loss: {test_loss:.6f} | MAE: {test_mae:.6f} | "
                f"LPIPS: {test_lpips:.6f} | SSIM: {test_ssim:.4f}"
            )
            accelerator.print(f"Learning Rate: {optimizer.param_groups[0]['lr']:.2e}")

            if config["logging"].get("use_wandb", False):
                wandb.log(
                    {
                        "epoch": epoch,
                        "train_loss": train_loss,
                        "val_loss": val_loss,
                        "val_mae": val_mae,
                        "val_lpips": val_lpips,
                        "val_ssim": val_ssim,
                        "test_loss": test_loss,
                        "test_mae": test_mae,
                        "test_lpips": test_lpips,
                        "test_ssim": test_ssim,
                        "learning_rate": optimizer.param_groups[0]["lr"],
                    }
                )

        # Save checkpoint
        if accelerator.is_local_main_process:
            checkpoint = {
                "epoch": epoch,
                "model_state_dict": accelerator.unwrap_model(model).state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_lpips": val_lpips,
                "test_loss": test_loss,
                "test_lpips": test_lpips,
            }

            # Save latest checkpoint
            checkpoint_path = os.path.join(save_dir, "checkpoints", "latest.pth")
            torch.save(checkpoint, checkpoint_path)

            # Save best checkpoint
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_path = os.path.join(save_dir, "checkpoints", "best.pth")
                torch.save(checkpoint, best_path)
                accelerator.print(f"✓ Saved best model (val_loss: {val_loss:.6f})")

    accelerator.print(f"\n{'='*80}")
    accelerator.print(f"Training completed!")
    accelerator.print(f"Best validation loss: {best_val_loss:.6f}")
    accelerator.print(f"{'='*80}\n")

    if accelerator.is_local_main_process and config["logging"].get("use_wandb", False):
        wandb.finish()


if __name__ == "__main__":
    main()
