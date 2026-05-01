"""
Evaluation Pipeline

Computes NMSE and BER for all estimators across the SNR sweep, plus
mismatched-MMSE analysis and pilot density sweep.
"""

import numpy as np
import torch
from tqdm import tqdm

from src.channel import (generate_tdl_channel, cir_to_ofdm_channel,
                          _PROFILES)
from src.pilots import (get_pilot_indices, get_data_indices,
                         extract_pilot_observations)
from src.ofdm import (modulate_bits, demodulate_symbols,
                       ofdm_modulate, ofdm_demodulate, equalize)
from src.estimators import (estimate_ls, estimate_ls_dft,
                              estimate_mmse, estimate_mmse_mismatched,
                              compute_R_HH, NNEstimator)
from src.train import _apply_channel_and_noise


def compute_nmse(H_true: np.ndarray, H_est: np.ndarray) -> float:
    """NMSE = E[‖H_true − H_est‖²] / E[‖H_true‖²]  (linear scale)."""
    num = np.mean(np.abs(H_true - H_est) ** 2)
    den = np.mean(np.abs(H_true) ** 2)
    return float(num / den)


def compute_ber(bits_tx: np.ndarray, bits_rx: np.ndarray) -> float:
    return float(np.mean(bits_tx != bits_rx))


# ---------------------------------------------------------------------------
# Single realization simulation helper
# ---------------------------------------------------------------------------

def _simulate_one(config, rng, snr_db, pilot_indices, data_indices,
                  pilot_values, R_HH_oracle, R_HH_mismatch,
                  nn_fc, nn_cnn):
    """Simulate one slot: channel → OFDM → all estimators → equalize → BER/NMSE."""
    N          = config["n_subcarriers"]
    n_guard    = config["n_guard"]
    cp_len     = config["cp_len"]
    modulation = config["modulation"]
    profile    = config["channel_model"]

    h = generate_tdl_channel(profile, config["delay_spread_ns"],
                              config["doppler_hz"], config["sampling_rate_hz"],
                              n_samples=1, n_realizations=1, rng=rng)
    H_true = cir_to_ofdm_channel(h, N, cp_len)[0]

    bits_per_sym = {"QPSK": 2, "16QAM": 4, "64QAM": 6, "256QAM": 8}[modulation]
    n_bits   = len(data_indices) * bits_per_sym
    bits_tx  = rng.integers(0, 2, size=n_bits).astype(np.int8)
    data_syms = modulate_bits(bits_tx, modulation)

    pv = np.ones(len(pilot_indices), dtype=complex)
    tx = ofdm_modulate(data_syms, pilot_indices, pv, N, cp_len, n_guard)
    rx = _apply_channel_and_noise(tx, h[0], snr_db, rng)
    rx_freq = ofdm_demodulate(rx, cp_len, N)

    def _decode(H_est):
        eq  = equalize(rx_freq, H_est, data_indices)
        bits = demodulate_symbols(eq, modulation)
        return bits[:n_bits]

    out = {"H_true": H_true}

    # LS linear
    out["H_ls"]   = estimate_ls(rx_freq, pilot_indices, pv, N)
    # LS DFT
    out["H_dft"]  = estimate_ls_dft(rx_freq, pilot_indices, pv, N)
    # MMSE oracle
    out["H_mmse"] = estimate_mmse(rx_freq, pilot_indices, pv, N, snr_db, R_HH_oracle)
    # MMSE mismatched
    out["H_mmse_mm"] = estimate_mmse_mismatched(rx_freq, pilot_indices, pv,
                                                 N, snr_db, R_HH_mismatch)
    # NN-FC
    if nn_fc is not None:
        H_pilots_noisy = extract_pilot_observations(rx_freq, pilot_indices, pv)
        out["H_nn_fc"] = nn_fc.estimate(H_pilots_noisy)
    # NN-CNN
    if nn_cnn is not None:
        H_pilots_noisy = extract_pilot_observations(rx_freq, pilot_indices, pv)
        out["H_nn_cnn"] = nn_cnn.estimate(H_pilots_noisy)
    # Perfect CSI
    out["H_perfect"] = H_true

    out["bits_tx"]       = bits_tx
    out["bits_ls"]       = _decode(out["H_ls"])
    out["bits_dft"]      = _decode(out["H_dft"])
    out["bits_mmse"]     = _decode(out["H_mmse"])
    out["bits_mmse_mm"]  = _decode(out["H_mmse_mm"])
    out["bits_perfect"]  = _decode(H_true)
    if nn_fc  is not None: out["bits_nn_fc"]  = _decode(out["H_nn_fc"])
    if nn_cnn is not None: out["bits_nn_cnn"] = _decode(out["H_nn_cnn"])

    return out


# ---------------------------------------------------------------------------
# Full SNR sweep
# ---------------------------------------------------------------------------

def evaluate_all_estimators(config: dict,
                             model_fc=None, model_cnn=None,
                             R_HH: np.ndarray = None,
                             mismatch_profile: str = "TDL-B",
                             rng: np.random.Generator = None) -> dict:
    """
    Evaluate all estimators across the SNR sweep.

    Parameters
    ----------
    config           : simulation config dict
    model_fc         : trained ChannelEstimatorNet (or None)
    model_cnn        : trained ChannelEstimatorCNN (or None)
    R_HH             : oracle channel covariance (computed from true profile)
    mismatch_profile : TDL profile used for mismatched MMSE (default TDL-B)
    rng              : random generator

    Returns
    -------
    results dict with per-estimator 'nmse_db' and 'ber' lists over SNR
    """
    if rng is None:
        rng = np.random.default_rng(42)

    N       = config["n_subcarriers"]
    n_pilots = config["n_pilots"]
    n_guard  = config["n_guard"]
    n_test   = config["n_test_samples"]
    snr_range = config["snr_range_db"]

    pilot_indices = get_pilot_indices(N, n_guard, n_pilots, pattern="comb")
    data_indices  = get_data_indices(N, n_guard, pilot_indices)
    pilot_values  = np.ones(n_pilots, dtype=complex)

    if R_HH is None:
        R_HH = compute_R_HH(_PROFILES[config["channel_model"]],
                             config["delay_spread_ns"],
                             config["sampling_rate_hz"], N)

    R_HH_mismatch = compute_R_HH(_PROFILES[mismatch_profile],
                                  config["delay_spread_ns"],
                                  config["sampling_rate_hz"], N)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    nn_fc  = (NNEstimator(model_fc,  device=device, arch="fc")
              if model_fc  is not None else None)
    nn_cnn = (NNEstimator(model_cnn, device=device, arch="cnn",
                           pilot_indices=pilot_indices, n_subcarriers=N)
              if model_cnn is not None else None)

    keys = ["ls", "dft", "mmse", "mmse_mm", "nn_fc", "nn_cnn", "perfect"]
    results = {"snr_db": snr_range}
    for k in keys:
        results[k] = {"nmse_db": [], "ber": []}

    active = np.arange(n_guard, N - n_guard)

    for snr_db in tqdm(snr_range, desc="Evaluating SNR"):
        accum = {k: {"nmse": [], "ber": []} for k in keys}

        for _ in range(n_test):
            sim = _simulate_one(config, rng, snr_db, pilot_indices,
                                data_indices, pilot_values,
                                R_HH, R_HH_mismatch, nn_fc, nn_cnn)
            bt = sim["bits_tx"]
            Ht = sim["H_true"][active]

            def _add(key, H_est_key, bits_key):
                if H_est_key in sim:
                    accum[key]["nmse"].append(
                        compute_nmse(Ht, sim[H_est_key][active]))
                    accum[key]["ber"].append(
                        compute_ber(bt, sim[bits_key]))

            _add("ls",      "H_ls",      "bits_ls")
            _add("dft",     "H_dft",     "bits_dft")
            _add("mmse",    "H_mmse",    "bits_mmse")
            _add("mmse_mm", "H_mmse_mm", "bits_mmse_mm")
            _add("perfect", "H_perfect", "bits_perfect")
            if nn_fc  is not None: _add("nn_fc",  "H_nn_fc",  "bits_nn_fc")
            if nn_cnn is not None: _add("nn_cnn", "H_nn_cnn", "bits_nn_cnn")

        def _to_db(lst):
            return 10 * np.log10(np.mean(lst) + 1e-12) if lst else None

        for k in keys:
            results[k]["nmse_db"].append(_to_db(accum[k]["nmse"]))
            results[k]["ber"].append(
                float(np.mean(accum[k]["ber"])) if accum[k]["ber"] else None)

    return results


# ---------------------------------------------------------------------------
# Pilot density sweep (LS and MMSE only — no re-training)
# ---------------------------------------------------------------------------

def evaluate_pilot_density(config: dict,
                            snr_db: float = 10.0,
                            pilot_counts: list = None,
                            n_trials: int = 500,
                            rng: np.random.Generator = None) -> dict:
    """
    NMSE vs number of pilots at a fixed SNR for LS-linear, LS-DFT, and MMSE.

    Illustrates where the DFT-based and MMSE methods gain the most over
    linear interpolation as pilot density decreases.

    Parameters
    ----------
    pilot_counts : list of pilot counts to sweep (default [2,4,6,8,12,16])
    """
    if rng is None:
        rng = np.random.default_rng(42)
    if pilot_counts is None:
        pilot_counts = [2, 4, 6, 8, 12, 16]

    N         = config["n_subcarriers"]
    n_guard   = config["n_guard"]
    cp_len    = config["cp_len"]
    profile   = config["channel_model"]

    results = {"n_pilots": pilot_counts,
               "ls":   [], "dft":  [], "mmse": []}

    for n_p in pilot_counts:
        pilot_idx = get_pilot_indices(N, n_guard, n_p, pattern="comb")
        pv    = np.ones(n_p, dtype=complex)
        R_HH  = compute_R_HH(_PROFILES[profile], config["delay_spread_ns"],
                              config["sampling_rate_hz"], N)
        active = np.arange(n_guard, N - n_guard)
        n_data = (N - 2 * n_guard) - n_p

        nmse_ls, nmse_dft, nmse_mmse = [], [], []
        for _ in range(n_trials):
            h = generate_tdl_channel(profile, config["delay_spread_ns"],
                                     config["doppler_hz"], config["sampling_rate_hz"],
                                     n_samples=1, n_realizations=1, rng=rng)
            H_true = cir_to_ofdm_channel(h, N, cp_len)[0]
            tx = ofdm_modulate(np.zeros(n_data, dtype=complex),
                               pilot_idx, pv, N, cp_len, n_guard)
            rx = _apply_channel_and_noise(tx, h[0], snr_db, rng)
            rx_freq = ofdm_demodulate(rx, cp_len, N)

            H_ls   = estimate_ls(rx_freq, pilot_idx, pv, N)
            H_dft  = estimate_ls_dft(rx_freq, pilot_idx, pv, N)
            H_mmse = estimate_mmse(rx_freq, pilot_idx, pv, N, snr_db, R_HH)

            nmse_ls.append(compute_nmse(H_true[active], H_ls[active]))
            nmse_dft.append(compute_nmse(H_true[active], H_dft[active]))
            nmse_mmse.append(compute_nmse(H_true[active], H_mmse[active]))

        def db(x): return 10 * np.log10(np.mean(x) + 1e-12)
        results["ls"].append(db(nmse_ls))
        results["dft"].append(db(nmse_dft))
        results["mmse"].append(db(nmse_mmse))

    return results
