"""
Dataset Generation and Training Loop
"""

import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from src.channel import generate_tdl_channel, cir_to_ofdm_channel
from src.pilots import (get_pilot_indices, extract_pilot_observations,
                         dft_interpolate)
from src.ofdm import ofdm_modulate, ofdm_demodulate


def _apply_channel_and_noise(tx: np.ndarray, h: np.ndarray,
                              snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Convolve with h, add AWGN at specified SNR (Es/N0 per active subcarrier)."""
    rx = np.convolve(tx, h)[:len(tx)]
    snr_lin = 10 ** (snr_db / 10.0)
    noise_var = 1.0 / snr_lin          # N0 = 1/SNR for unit-power constellations
    noise = np.sqrt(noise_var / 2) * (
        rng.standard_normal(len(rx)) + 1j * rng.standard_normal(len(rx)))
    return rx + noise


def generate_dataset(config: dict, n_samples: int,
                     snr_range_db: tuple,
                     mixed_tdl: bool = False,
                     seed: int = None) -> dict:
    """
    Generate labelled training / validation data.

    Returns a dict with:
      'X_fc'  : (n_samples, 2*n_pilots)  — normalised pilot obs for FC net
      'X_cnn' : (n_samples, 2, N)        — DFT-interpolated LS estimate for CNN
      'Y'     : (n_samples, 2*N)         — normalised true channel for FC net
      'Y_2d'  : (n_samples, 2, N)        — same, reshaped for CNN

    Normalisation: each sample is divided by scale = mean(|H_pilots_noisy|).
    This makes the training distribution SNR-invariant and consistent with
    the normalisation applied inside NNEstimator at inference time.

    Parameters
    ----------
    config        : simulation config dict
    n_samples     : number of (input, target) pairs to generate
    snr_range_db  : (snr_min, snr_max) — SNR drawn uniformly per sample
    mixed_tdl     : if True, randomly select TDL-A/B/C per sample (robustness)
    seed          : optional random seed
    """
    rng = np.random.default_rng(seed)

    N = config["n_subcarriers"]
    n_pilots = config["n_pilots"]
    n_guard = config["n_guard"]
    cp_len = config["cp_len"]
    delay_spread_ns = config["delay_spread_ns"]
    doppler_hz = config["doppler_hz"]
    fs = config["sampling_rate_hz"]
    profiles = ["TDL-A", "TDL-B", "TDL-C"] if mixed_tdl else [config["channel_model"]]

    pilot_indices = get_pilot_indices(N, n_guard, n_pilots, pattern="comb")
    pilot_values = np.ones(n_pilots, dtype=complex)
    n_active = N - 2 * n_guard
    n_data = n_active - n_pilots
    snr_min, snr_max = snr_range_db

    X_fc  = np.zeros((n_samples, 2 * n_pilots), dtype=np.float32)
    X_cnn = np.zeros((n_samples, 2, N),         dtype=np.float32)
    Y     = np.zeros((n_samples, 2 * N),         dtype=np.float32)

    for i in tqdm(range(n_samples), desc="Generating dataset", leave=False):
        snr_db  = rng.uniform(snr_min, snr_max)
        profile = rng.choice(profiles)

        h = generate_tdl_channel(profile, delay_spread_ns, doppler_hz,
                                  fs, n_samples=1, n_realizations=1, rng=rng)
        H_full = cir_to_ofdm_channel(h, N, cp_len)[0]   # (N,) complex, true channel

        # Pilot-only OFDM symbol through channel + noise
        tx = ofdm_modulate(np.zeros(n_data, dtype=complex),
                           pilot_indices, pilot_values, N, cp_len, n_guard)
        rx = _apply_channel_and_noise(tx, h[0], snr_db, rng)
        rx_freq = ofdm_demodulate(rx, cp_len, N)
        H_pilots_noisy = extract_pilot_observations(rx_freq, pilot_indices, pilot_values)

        # --- Normalise by mean pilot magnitude (same as NNEstimator at inference) ---
        scale = np.mean(np.abs(H_pilots_noisy)) + 1e-10
        H_pilots_norm = H_pilots_noisy / scale
        H_full_norm   = H_full / scale

        # FC input: flat real/imag pilot vector
        X_fc[i, :n_pilots] = H_pilots_norm.real
        X_fc[i, n_pilots:] = H_pilots_norm.imag

        # CNN input: DFT-interpolated LS estimate, shape (2, N)
        H_dft = dft_interpolate(H_pilots_noisy, pilot_indices, N) / scale
        X_cnn[i, 0] = H_dft.real
        X_cnn[i, 1] = H_dft.imag

        # Target
        Y[i, :N] = H_full_norm.real
        Y[i, N:] = H_full_norm.imag

    Y_2d = Y.reshape(n_samples, 2, N)

    return {"X_fc": X_fc, "X_cnn": X_cnn, "Y": Y, "Y_2d": Y_2d}


def train_model(model: nn.Module, dataset_train: dict, dataset_val: dict,
                config: dict, arch: str = "fc") -> dict:
    """
    Training loop: Adam + ReduceLROnPlateau + early stopping.

    Parameters
    ----------
    model         : ChannelEstimatorNet or ChannelEstimatorCNN
    dataset_train : dict returned by generate_dataset
    dataset_val   : dict returned by generate_dataset
    config        : simulation config dict
    arch          : 'fc' uses (X_fc, Y); 'cnn' uses (X_cnn, Y_2d)

    Returns
    -------
    history : dict with 'train_loss', 'val_loss', 'best_epoch'
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)

    ckpt_name = f"best_model_{arch}.pt"
    checkpoint_path = os.path.join(config["checkpoint_dir"], ckpt_name)
    os.makedirs(config["checkpoint_dir"], exist_ok=True)

    # Select correct input/target arrays
    if arch == "fc":
        X_tr = torch.from_numpy(dataset_train["X_fc"])
        Y_tr = torch.from_numpy(dataset_train["Y"])
        X_v  = torch.from_numpy(dataset_val["X_fc"])
        Y_v  = torch.from_numpy(dataset_val["Y"])
    else:  # cnn
        X_tr = torch.from_numpy(dataset_train["X_cnn"])
        Y_tr = torch.from_numpy(dataset_train["Y_2d"])
        X_v  = torch.from_numpy(dataset_val["X_cnn"])
        Y_v  = torch.from_numpy(dataset_val["Y_2d"])

    train_loader = DataLoader(TensorDataset(X_tr, Y_tr),
                              batch_size=config["batch_size"],
                              shuffle=True, num_workers=0)

    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=5, factor=0.5)
    criterion = nn.MSELoss()

    history = {"train_loss": [], "val_loss": [], "best_epoch": 0}
    best_val = float("inf")
    patience_counter = 0

    for epoch in range(1, config["n_epochs"] + 1):
        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(xb)
        train_loss /= len(X_tr)

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_v.to(device)), Y_v.to(device)).item()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        scheduler.step(val_loss)

        if val_loss < best_val:
            best_val = val_loss
            history["best_epoch"] = epoch
            torch.save(model.state_dict(), checkpoint_path)
            patience_counter = 0
        else:
            patience_counter += 1

        if epoch % 10 == 0:
            print(f"Epoch {epoch:4d} | train={train_loss:.6f} | val={val_loss:.6f} "
                  f"| lr={optimizer.param_groups[0]['lr']:.2e}")

        if patience_counter >= config["patience"]:
            print(f"Early stopping at epoch {epoch}.")
            break

    model.load_state_dict(torch.load(checkpoint_path, map_location=device,
                                      weights_only=True))
    print(f"Best epoch: {history['best_epoch']} | best val loss: {best_val:.6f}")
    return history


def compute_complexity(config: dict) -> dict:
    """
    Estimate computational complexity of each estimator.

    Returns FLOPs (multiply-add = 1 op) for a single channel estimation call.
    """
    N = config["n_subcarriers"]
    K = config["n_pilots"]
    L = max(2, K // 2)   # delay taps used by DFT method

    # LS linear interpolation: trivial O(N)
    flops_ls = N

    # DFT interpolation: build F_a (K×L), lstsq O(KL^2 + L^3), eval F_full O(NL)
    flops_dft = K * L**2 + L**3 + N * L

    # MMSE: solve (K×K) linear system + K×N mat-vec
    flops_mmse = K**3 + K**2 + N * K

    # FC net: sum over linear layers
    fc_layers = [(2*K, 256), (256, 512), (512, 512), (512, 256), (256, 2*N)]
    flops_fc = sum(2 * i * o for i, o in fc_layers)   # multiply-add per layer

    # CNN net: 8 conv layers, filter C=64, kernel k=9, signal length N
    #   layer 1:  2 × C × k × N ops
    #   layers 2-7: C × C × k × N  (×6)
    #   layer 8:  C × 2 × k × N
    C, k, n_cnn_layers = 64, 9, 8
    flops_cnn = (2 * C * k * N                   # layer 1
                 + (n_cnn_layers - 2) * C * C * k * N  # middle layers
                 + C * 2 * k * N)                # last layer

    return {
        "LS (linear interp)":  flops_ls,
        "LS (DFT interp)":     flops_dft,
        "MMSE (oracle)":       flops_mmse,
        "NN-FC":               flops_fc,
        "NN-CNN":              flops_cnn,
    }
