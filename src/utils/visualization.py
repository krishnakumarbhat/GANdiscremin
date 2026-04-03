"""Visualization utilities for GAN experiments."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision.utils import make_grid


def save_generated_images(generator, latent_dim, device, epoch, output_dir,
                          n_images=64, channels=1):
    """Generate and save a grid of images."""
    generator.eval()
    with torch.no_grad():
        z = torch.randn(n_images, latent_dim, device=device)
        fake = generator(z).cpu()
    grid = make_grid(fake, nrow=8, normalize=True, value_range=(-1, 1))
    grid_np = grid.permute(1, 2, 0).numpy()
    if channels == 1:
        grid_np = grid_np[:, :, 0]

    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    ax.imshow(grid_np, cmap="gray" if channels == 1 else None)
    ax.axis("off")
    ax.set_title(f"Epoch {epoch}")
    os.makedirs(output_dir, exist_ok=True)
    fig.savefig(os.path.join(output_dir, f"epoch_{epoch:04d}.png"),
                dpi=100, bbox_inches="tight")
    plt.close(fig)
    generator.train()


def save_conditional_images(generator, latent_dim, num_classes, device,
                            epoch, output_dir, channels=1):
    """Generate class-conditional images (for CGAN/ACGAN)."""
    generator.eval()
    with torch.no_grad():
        z = torch.randn(num_classes * 10, latent_dim, device=device)
        labels = torch.arange(num_classes, device=device).repeat(10)
        fake = generator(z, labels).cpu()
    grid = make_grid(fake, nrow=num_classes, normalize=True, value_range=(-1, 1))
    grid_np = grid.permute(1, 2, 0).numpy()
    if channels == 1:
        grid_np = grid_np[:, :, 0]

    fig, ax = plt.subplots(1, 1, figsize=(10, 10))
    ax.imshow(grid_np, cmap="gray" if channels == 1 else None)
    ax.axis("off")
    ax.set_title(f"Conditional - Epoch {epoch}")
    os.makedirs(output_dir, exist_ok=True)
    fig.savefig(os.path.join(output_dir, f"cond_epoch_{epoch:04d}.png"),
                dpi=100, bbox_inches="tight")
    plt.close(fig)
    generator.train()


def plot_training_curves(losses, output_dir, model_name):
    """Plot and save G/D loss curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(losses["d_loss"], label="D Loss", alpha=0.7)
    ax1.set_title(f"{model_name} - Discriminator Loss")
    ax1.set_xlabel("Iteration")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(losses["g_loss"], label="G Loss", alpha=0.7, color="orange")
    ax2.set_title(f"{model_name} - Generator Loss")
    ax2.set_xlabel("Iteration")
    ax2.set_ylabel("Loss")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    fig.savefig(os.path.join(output_dir, "loss_curves.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_comparison_report(results, output_dir):
    """Create comparison charts across all GAN variants."""
    names = [r["name"] for r in results]
    fids = [r["fid"] for r in results]
    is_means = [r["is_mean"] for r in results]
    times = [r["train_time"] for r in results]

    fig, axes = plt.subplots(1, 3, figsize=(20, 6))

    # FID (lower is better)
    bars = axes[0].barh(names, fids, color="steelblue")
    axes[0].set_xlabel("FID Score (lower = better)")
    axes[0].set_title("Fréchet Inception Distance")
    axes[0].invert_yaxis()
    for bar, val in zip(bars, fids):
        axes[0].text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                     f"{val:.1f}", va="center", fontsize=8)

    # IS (higher is better)
    bars = axes[1].barh(names, is_means, color="darkorange")
    axes[1].set_xlabel("IS Score (higher = better)")
    axes[1].set_title("Inception Score")
    axes[1].invert_yaxis()
    for bar, val in zip(bars, is_means):
        axes[1].text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                     f"{val:.2f}", va="center", fontsize=8)

    # Training time
    bars = axes[2].barh(names, times, color="forestgreen")
    axes[2].set_xlabel("Training Time (seconds)")
    axes[2].set_title("Training Duration")
    axes[2].invert_yaxis()
    for bar, val in zip(bars, times):
        axes[2].text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                     f"{val:.0f}s", va="center", fontsize=8)

    fig.suptitle("GAN Algorithm Comparison on Fashion-MNIST", fontsize=14, y=1.02)
    fig.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    fig.savefig(os.path.join(output_dir, "comparison_report.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)
