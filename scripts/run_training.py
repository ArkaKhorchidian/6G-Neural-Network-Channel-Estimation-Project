"""
Training Entry Point

Usage:
    # Train FC network on TDL-A
    python scripts/run_training.py --arch fc --epochs 100 --seed 42

    # Train CNN on mixed TDL-A/B/C (robustness)
    python scripts/run_training.py --arch cnn --mixed-tdl --epochs 100 --seed 42
"""

import argparse
import os
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import CONFIG
from src.model import ChannelEstimatorNet, ChannelEstimatorCNN
from src.train import generate_dataset, train_model, compute_complexity


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--arch",      default="fc",   choices=["fc", "cnn"],
                   help="Network architecture: fc (baseline) or cnn (residual)")
    p.add_argument("--channel",   default="TDL-A",
                   choices=["TDL-A", "TDL-B", "TDL-C"])
    p.add_argument("--mixed-tdl", action="store_true",
                   help="Train on TDL-A + TDL-B + TDL-C jointly for robustness")
    p.add_argument("--epochs",    type=int, default=None)
    p.add_argument("--seed",      type=int, default=42)
    return p.parse_args()


def plot_training_curves(history: dict, figures_dir: str, arch: str):
    os.makedirs(figures_dir, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)
    best   = history["best_epoch"]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, history["train_loss"], label="Train Loss", color="steelblue")
    ax.plot(epochs, history["val_loss"],   label="Val Loss",   color="darkorange")
    ax.axvline(x=best, color="gray", linestyle="--",
               label=f"Best Epoch ({best})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.set_title(f"Training and Validation Loss ({arch.upper()})")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = os.path.join(figures_dir, f"training_curves_{arch}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved: {path}")


def print_complexity(config):
    flops = compute_complexity(config)
    print("\n--- Computational Complexity (multiply-adds per call) ---")
    max_name = max(len(k) for k in flops)
    for name, f in flops.items():
        print(f"  {name:<{max_name}} :  {f:>12,}")
    print()


def main():
    args = parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    config = dict(CONFIG)
    config["channel_model"] = args.channel
    if args.epochs is not None:
        config["n_epochs"] = args.epochs

    mixed = args.mixed_tdl
    print(f"Architecture  : {args.arch.upper()}")
    print(f"Channel model : {config['channel_model']}" +
          (" + TDL-B + TDL-C (mixed)" if mixed else ""))
    print(f"Train SNR     : {config['snr_train_range_db']} dB")
    print(f"Train samples : {config['n_train_samples']}")
    print(f"Max epochs    : {config['n_epochs']}")
    print(f"Seed          : {args.seed}\n")

    print("Generating training set...")
    ds_train = generate_dataset(config, config["n_train_samples"],
                                 config["snr_train_range_db"],
                                 mixed_tdl=mixed, seed=args.seed)

    print("Generating validation set...")
    ds_val = generate_dataset(config, config["n_val_samples"],
                               config["snr_train_range_db"],
                               mixed_tdl=mixed, seed=args.seed + 1)

    N = config["n_subcarriers"]
    K = config["n_pilots"]

    if args.arch == "fc":
        model = ChannelEstimatorNet(n_pilots=K, n_subcarriers=N)
    else:
        model = ChannelEstimatorCNN(n_subcarriers=N)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {n_params:,}\n")

    print("Training...")
    history = train_model(model, ds_train, ds_val, config, arch=args.arch)

    print(f"\nFinal val loss : {min(history['val_loss']):.6f}")
    print(f"Best epoch     : {history['best_epoch']}")

    plot_training_curves(history, config["figures_dir"], args.arch)
    print_complexity(config)


if __name__ == "__main__":
    main()
