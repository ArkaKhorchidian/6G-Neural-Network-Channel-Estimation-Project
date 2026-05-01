"""
Evaluation Entry Point — generates all publication figures.

Usage:
    python scripts/run_evaluation.py \\
        [--fc-checkpoint   results/checkpoints/best_model_fc.pt] \\
        [--cnn-checkpoint  results/checkpoints/best_model_cnn.pt] \\
        [--channel TDL-A]  [--mismatch-profile TDL-B]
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
from src.channel import _PROFILES, generate_tdl_channel, cir_to_ofdm_channel
from src.estimators import (compute_R_HH, NNEstimator,
                              estimate_ls, estimate_ls_dft,
                              estimate_mmse, estimate_mmse_mismatched)
from src.pilots import (get_pilot_indices, get_data_indices,
                         extract_pilot_observations)
from src.ofdm import ofdm_modulate, ofdm_demodulate
from src.train import _apply_channel_and_noise, compute_complexity
from src.evaluate import (evaluate_all_estimators, evaluate_pilot_density,
                           compute_nmse)


# ---------------------------------------------------------------------------
# Style constants
# ---------------------------------------------------------------------------
LS_S    = dict(color="royalblue",   ls="--",  marker="o", markevery=4, lw=1.5)
DFT_S   = dict(color="mediumseagreen", ls=":", marker="D", markevery=4, lw=1.5)
MMSE_S  = dict(color="darkorange",  ls="-.",  marker="s", markevery=4, lw=1.5)
MM_S    = dict(color="saddlebrown", ls=":",   marker="P", markevery=4, lw=1.5)
FC_S    = dict(color="crimson",     ls="-",   marker="^", markevery=4, lw=2.0)
CNN_S   = dict(color="mediumpurple",ls="-",   marker="v", markevery=4, lw=2.0)
PERF_S  = dict(color="black",       ls="--",  lw=1.2)

plt.rcParams.update({"font.size": 12})


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--fc-checkpoint",
                   default="results/checkpoints/best_model_fc.pt")
    p.add_argument("--cnn-checkpoint",
                   default="results/checkpoints/best_model_cnn.pt")
    p.add_argument("--channel",           default="TDL-A",
                   choices=["TDL-A", "TDL-B", "TDL-C"])
    p.add_argument("--mismatch-profile",  default="TDL-B",
                   choices=["TDL-A", "TDL-B", "TDL-C"])
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


# ---------------------------------------------------------------------------
# Load helpers
# ---------------------------------------------------------------------------

def _load_model(path, arch, config):
    N, K = config["n_subcarriers"], config["n_pilots"]
    if arch == "fc":
        model = ChannelEstimatorNet(n_pilots=K, n_subcarriers=N)
    else:
        model = ChannelEstimatorCNN(n_subcarriers=N)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if os.path.exists(path):
        model.load_state_dict(torch.load(path, map_location=device,
                                          weights_only=True))
        print(f"Loaded [{arch.upper()}] checkpoint: {path}")
        return model
    else:
        print(f"WARNING: [{arch.upper()}] checkpoint not found at {path}. "
              f"Skipping {arch.upper()} estimator.")
        return None


# ---------------------------------------------------------------------------
# Figure 1 — NMSE vs SNR (all estimators)
# ---------------------------------------------------------------------------

def fig_nmse_vs_snr(results, figures_dir, channel):
    snr = results["snr_db"]
    fig, ax = plt.subplots(figsize=(9, 5.5))

    ax.plot(snr, results["ls"]["nmse_db"],     label="LS (linear)",  **LS_S)
    ax.plot(snr, results["dft"]["nmse_db"],    label="LS (DFT)",     **DFT_S)
    ax.plot(snr, results["mmse"]["nmse_db"],   label="MMSE (oracle)",**MMSE_S)
    ax.plot(snr, results["mmse_mm"]["nmse_db"],label="MMSE (mismatched)", **MM_S)
    if any(v is not None for v in results["nn_fc"]["nmse_db"]):
        ax.plot(snr, results["nn_fc"]["nmse_db"],  label="NN-FC",    **FC_S)
    if any(v is not None for v in results["nn_cnn"]["nmse_db"]):
        ax.plot(snr, results["nn_cnn"]["nmse_db"], label="NN-CNN",   **CNN_S)

    ax.set_xlabel("SNR (dB)"); ax.set_ylabel("NMSE (dB)")
    ax.set_title(f"Channel Estimation NMSE vs SNR — {channel}")
    ax.legend(loc="upper right", fontsize=10); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _save(fig, figures_dir, "nmse_vs_snr.png")


# ---------------------------------------------------------------------------
# Figure 2 — BER vs SNR
# ---------------------------------------------------------------------------

def fig_ber_vs_snr(results, figures_dir, channel):
    snr = results["snr_db"]
    clip = lambda v: np.clip(v, 1e-5, 1)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.semilogy(snr, clip(results["ls"]["ber"]),      label="LS (linear)",  **LS_S)
    ax.semilogy(snr, clip(results["dft"]["ber"]),     label="LS (DFT)",     **DFT_S)
    ax.semilogy(snr, clip(results["mmse"]["ber"]),    label="MMSE (oracle)",**MMSE_S)
    ax.semilogy(snr, clip(results["mmse_mm"]["ber"]), label="MMSE (mismatched)", **MM_S)
    if any(v is not None for v in results["nn_fc"]["ber"]):
        ax.semilogy(snr, clip(results["nn_fc"]["ber"]),  label="NN-FC",     **FC_S)
    if any(v is not None for v in results["nn_cnn"]["ber"]):
        ax.semilogy(snr, clip(results["nn_cnn"]["ber"]), label="NN-CNN",    **CNN_S)
    ax.semilogy(snr, clip(results["perfect"]["ber"]),
                label="Perfect CSI", **PERF_S)

    ax.set_xlabel("SNR (dB)"); ax.set_ylabel("BER")
    ax.set_ylim([1e-4, 1])
    ax.set_title(f"BER vs SNR (QPSK, ZF Equalization) — {channel}")
    ax.legend(loc="upper right", fontsize=10); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _save(fig, figures_dir, "ber_vs_snr.png")


# ---------------------------------------------------------------------------
# Figure 3 — Mismatched MMSE spotlight
# ---------------------------------------------------------------------------

def fig_mismatched_mmse(results, figures_dir, channel, mismatch_profile):
    """
    Isolates the mismatched-statistics scenario: oracle MMSE vs mismatched
    MMSE vs NN.  Key finding: when R_HH is wrong, MMSE loses its advantage
    and the NN (which never relied on explicit statistics) remains robust.
    """
    snr = results["snr_db"]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(snr, results["mmse"]["nmse_db"],
            label=f"MMSE — oracle ({channel})", **MMSE_S)
    ax.plot(snr, results["mmse_mm"]["nmse_db"],
            label=f"MMSE — mismatched ({mismatch_profile} stats)", **MM_S)
    if any(v is not None for v in results["nn_fc"]["nmse_db"]):
        ax.plot(snr, results["nn_fc"]["nmse_db"],  label="NN-FC",  **FC_S)
    if any(v is not None for v in results["nn_cnn"]["nmse_db"]):
        ax.plot(snr, results["nn_cnn"]["nmse_db"], label="NN-CNN", **CNN_S)

    ax.set_xlabel("SNR (dB)"); ax.set_ylabel("NMSE (dB)")
    ax.set_title("Robustness to Channel Statistics Mismatch")
    ax.legend(loc="upper right", fontsize=10); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _save(fig, figures_dir, "mismatched_mmse.png")


# ---------------------------------------------------------------------------
# Figure 4 — Single channel realization
# ---------------------------------------------------------------------------

def fig_channel_realization(config, model_fc, model_cnn, R_HH, figures_dir,
                              snr_db=10.0, seed=0):
    rng = np.random.default_rng(seed)
    N, K = config["n_subcarriers"], config["n_pilots"]
    cp   = config["cp_len"]
    pi   = get_pilot_indices(N, config["n_guard"], K, pattern="comb")
    pv   = np.ones(K, dtype=complex)
    di   = get_data_indices(N, config["n_guard"], pi)

    h     = generate_tdl_channel(config["channel_model"], config["delay_spread_ns"],
                                  config["doppler_hz"], config["sampling_rate_hz"],
                                  1, 1, rng=rng)
    H_true = cir_to_ofdm_channel(h, N, cp)[0]

    tx = ofdm_modulate(np.zeros(len(di), dtype=complex), pi, pv, N, cp,
                        config["n_guard"])
    rx = _apply_channel_and_noise(tx, h[0], snr_db, rng)
    rx_freq = ofdm_demodulate(rx, cp, N)

    H_ls  = estimate_ls(rx_freq, pi, pv, N)
    H_dft = estimate_ls_dft(rx_freq, pi, pv, N)
    H_mmse= estimate_mmse(rx_freq, pi, pv, N, snr_db, R_HH)
    H_p   = extract_pilot_observations(rx_freq, pi, pv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sc = np.arange(N)
    db = lambda x: 20 * np.log10(np.abs(x) + 1e-12)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(sc, db(H_true), color="black", lw=2, label="True channel")
    ax.plot(sc, db(H_ls),   label="LS (linear)", **LS_S)
    ax.plot(sc, db(H_dft),  label="LS (DFT)",    **DFT_S)
    ax.plot(sc, db(H_mmse), label="MMSE",        **MMSE_S)
    if model_fc is not None:
        nn = NNEstimator(model_fc, device=device, arch="fc")
        ax.plot(sc, db(nn.estimate(H_p)), label="NN-FC",  **FC_S)
    if model_cnn is not None:
        nn = NNEstimator(model_cnn, device=device, arch="cnn",
                         pilot_indices=pi, n_subcarriers=N)
        ax.plot(sc, db(nn.estimate(H_p)), label="NN-CNN", **CNN_S)

    ax.set_xlabel("Subcarrier index")
    ax.set_ylabel(r"$|H(f)|$ (dB)")
    ax.set_title(f"Channel Frequency Response — Single Realization, SNR={snr_db:.0f} dB")
    ax.legend(loc="upper right", fontsize=10); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _save(fig, figures_dir, "channel_realization.png")


# ---------------------------------------------------------------------------
# Figure 5 — TDL profile comparison (NN robustness / generalisation)
# ---------------------------------------------------------------------------

def fig_tdl_comparison(config, model_fc, model_cnn, figures_dir, seed=42):
    colors = {"TDL-A": "crimson", "TDL-B": "forestgreen", "TDL-C": "darkorchid"}
    device = "cuda" if torch.cuda.is_available() else "cpu"

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)

    for ax, (arch, model) in zip(axes, [("FC", model_fc), ("CNN", model_cnn)]):
        if model is None:
            ax.set_title(f"NN-{arch} (not available)")
            continue

        nn = NNEstimator(model, device=device, arch=arch.lower(),
                         pilot_indices=get_pilot_indices(
                             config["n_subcarriers"], config["n_guard"],
                             config["n_pilots"], "comb"),
                         n_subcarriers=config["n_subcarriers"])

        for prof, color in colors.items():
            cfg = dict(config); cfg["channel_model"] = prof
            rng = np.random.default_rng(seed)
            N, cp = cfg["n_subcarriers"], cfg["cp_len"]
            pi = get_pilot_indices(N, cfg["n_guard"], cfg["n_pilots"], "comb")
            pv = np.ones(cfg["n_pilots"], dtype=complex)
            di = get_data_indices(N, cfg["n_guard"], pi)
            active = np.arange(cfg["n_guard"], N - cfg["n_guard"])

            nmse_per_snr = []
            for snr_db in cfg["snr_range_db"]:
                lst = []
                for _ in range(300):
                    h = generate_tdl_channel(prof, cfg["delay_spread_ns"],
                                             cfg["doppler_hz"],
                                             cfg["sampling_rate_hz"], 1, 1, rng=rng)
                    H_true = cir_to_ofdm_channel(h, N, cp)[0]
                    tx = ofdm_modulate(np.zeros(len(di), dtype=complex),
                                       pi, pv, N, cp, cfg["n_guard"])
                    rx = _apply_channel_and_noise(tx, h[0], snr_db, rng)
                    rx_f = ofdm_demodulate(rx, cp, N)
                    H_p  = extract_pilot_observations(rx_f, pi, pv)
                    H_nn = nn.estimate(H_p)
                    lst.append(compute_nmse(H_true[active], H_nn[active]))
                nmse_per_snr.append(10 * np.log10(np.mean(lst) + 1e-12))

            ax.plot(cfg["snr_range_db"], nmse_per_snr,
                    label=prof, color=color, marker="^", markevery=4)

        ax.set_xlabel("SNR (dB)"); ax.set_ylabel("NMSE (dB)")
        ax.set_title(f"NN-{arch}: NMSE vs SNR by TDL Profile")
        ax.legend(loc="upper right", fontsize=10); ax.grid(True, alpha=0.3)

    fig.suptitle("NN Generalisation Across TDL Profiles (trained on TDL-A/B/C mix)")
    fig.tight_layout()
    _save(fig, figures_dir, "nmse_vs_snr_tdl_comparison.png")


# ---------------------------------------------------------------------------
# Figure 6 — Pilot density sweep
# ---------------------------------------------------------------------------

def fig_pilot_density(config, figures_dir, snr_db=10.0):
    print(f"Running pilot density sweep at SNR={snr_db} dB...")
    res = evaluate_pilot_density(config, snr_db=snr_db, n_trials=500)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(res["n_pilots"], res["ls"],   label="LS (linear)", **LS_S)
    ax.plot(res["n_pilots"], res["dft"],  label="LS (DFT)",    **DFT_S)
    ax.plot(res["n_pilots"], res["mmse"], label="MMSE (oracle)", **MMSE_S)
    ax.set_xlabel("Number of Pilots")
    ax.set_ylabel("NMSE (dB)")
    ax.set_title(f"NMSE vs Pilot Density — TDL-A, SNR={snr_db:.0f} dB")
    ax.legend(loc="upper right", fontsize=10); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _save(fig, figures_dir, "nmse_vs_pilot_density.png")


# ---------------------------------------------------------------------------
# Summary table + complexity
# ---------------------------------------------------------------------------

def print_summary_table(results):
    snr = results["snr_db"]
    keys = ["ls", "dft", "mmse", "mmse_mm", "nn_fc", "nn_cnn"]
    labels = ["LS-lin", "LS-DFT", "MMSE-ora", "MMSE-mm", "NN-FC", "NN-CNN"]
    w = 10

    header = f"{'SNR':>7}" + "".join(f"{l:>{w}}" for l in labels)
    print("\n--- NMSE (dB) ---")
    print(header); print("-" * len(header))
    for i, s in enumerate(snr):
        row = f"{s:>7.1f}"
        for k in keys:
            v = results[k]["nmse_db"][i]
            row += f"{v:>{w}.2f}" if v is not None else f"{'N/A':>{w}}"
        print(row)

    print("\n--- BER ---")
    print(header); print("-" * len(header))
    for i, s in enumerate(snr):
        row = f"{s:>7.1f}"
        for k in keys:
            v = results[k]["ber"][i]
            row += f"{v:>{w}.4f}" if v is not None else f"{'N/A':>{w}}"
        print(row)


def print_complexity_table(config):
    flops = compute_complexity(config)
    print("\n--- Computational Complexity (multiply-adds per estimation call) ---")
    mx = max(len(k) for k in flops)
    for name, f in flops.items():
        bar = "█" * max(1, int(30 * f / max(flops.values())))
        print(f"  {name:<{mx}} :  {f:>12,}  {bar}")
    print()


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def _save(fig, figures_dir, name):
    os.makedirs(figures_dir, exist_ok=True)
    path = os.path.join(figures_dir, name)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved: {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    config = dict(CONFIG)
    config["channel_model"] = args.channel

    model_fc  = _load_model(args.fc_checkpoint,  "fc",  config)
    model_cnn = _load_model(args.cnn_checkpoint, "cnn", config)

    R_HH = compute_R_HH(_PROFILES[args.channel], config["delay_spread_ns"],
                         config["sampling_rate_hz"], config["n_subcarriers"])

    print(f"\nEvaluating on {config['n_test_samples']} samples per SNR point...")
    rng = np.random.default_rng(args.seed)
    results = evaluate_all_estimators(
        config, model_fc=model_fc, model_cnn=model_cnn,
        R_HH=R_HH, mismatch_profile=args.mismatch_profile, rng=rng)

    print_summary_table(results)
    print_complexity_table(config)

    # Figures
    fdir = config["figures_dir"]
    fig_nmse_vs_snr(results, fdir, args.channel)
    fig_ber_vs_snr(results, fdir, args.channel)
    fig_mismatched_mmse(results, fdir, args.channel, args.mismatch_profile)
    fig_channel_realization(config, model_fc, model_cnn, R_HH, fdir,
                             snr_db=10.0, seed=args.seed)
    if model_fc is not None or model_cnn is not None:
        fig_tdl_comparison(config, model_fc, model_cnn, fdir, seed=args.seed)
    fig_pilot_density(config, fdir, snr_db=10.0)

    print("\nDone. All figures saved to:", fdir)


if __name__ == "__main__":
    main()
