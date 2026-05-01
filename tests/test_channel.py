"""Unit tests for channel model."""

import numpy as np
import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.channel import generate_tdl_channel, cir_to_ofdm_channel, apply_channel

FS = 15.36e6
DELAY_NS = 30
DOPPLER = 10
N_SC = 64
CP = 16
N_REAL = 500


def test_cir_total_power_normalized():
    """Total CIR power ≈ 1 when averaged over many realizations."""
    rng = np.random.default_rng(10)
    h = generate_tdl_channel("TDL-A", DELAY_NS, DOPPLER, FS,
                              n_samples=1, n_realizations=N_REAL, rng=rng)
    # Average power per realization = sum of |h_l|^2 over taps
    power_per_real = np.sum(np.abs(h) ** 2, axis=1)  # (N_REAL,)
    mean_power = np.mean(power_per_real)
    assert abs(mean_power - 1.0) < 0.15, f"Mean CIR power = {mean_power:.4f}"


def test_cp_greater_than_max_delay():
    """CIR max delay in samples must be < CP length; otherwise assertion fires."""
    rng = np.random.default_rng(11)
    h = generate_tdl_channel("TDL-A", DELAY_NS, DOPPLER, FS,
                              n_samples=1, n_realizations=1, rng=rng)
    # This should NOT raise (CP=16 >> max delay for 30ns spread at 15.36MHz)
    H = cir_to_ofdm_channel(h, N_SC, CP)
    assert H.shape == (1, N_SC)


def test_cp_assertion_fires_when_violated():
    """cir_to_ofdm_channel raises AssertionError if n_taps > cp_len."""
    rng = np.random.default_rng(12)
    # Force a large delay spread so max tap exceeds tiny CP
    h = generate_tdl_channel("TDL-A", 5000, DOPPLER, FS,
                              n_samples=1, n_realizations=1, rng=rng)
    if h.shape[1] > 4:   # only test if delay is actually > tiny_cp
        with pytest.raises(AssertionError):
            cir_to_ofdm_channel(h, N_SC, cp_len=4)


def test_fft_channel_shape():
    """cir_to_ofdm_channel returns shape (n_realizations, n_subcarriers)."""
    rng = np.random.default_rng(13)
    h = generate_tdl_channel("TDL-A", DELAY_NS, DOPPLER, FS,
                              n_samples=1, n_realizations=10, rng=rng)
    H = cir_to_ofdm_channel(h, N_SC, CP)
    assert H.shape == (10, N_SC)


def test_awgn_power_matches_snr():
    """AWGN power matches specified SNR within 0.5 dB over many trials."""
    rng = np.random.default_rng(14)
    target_snr_db = 10.0
    target_snr_lin = 10 ** (target_snr_db / 10.0)

    n_trials = 2000
    measured_snrs = []

    for _ in range(n_trials):
        # Unit-power signal (matches Es=1 assumption)
        sig = (rng.standard_normal(N_SC) + 1j * rng.standard_normal(N_SC)) / np.sqrt(2)
        # apply_channel with identity CIR
        h_identity = np.array([1.0 + 0j])
        rx = apply_channel(sig, h_identity, target_snr_db, rng=rng)
        noise = rx[:len(sig)] - sig
        # SNR = Es/N0 = 1 / noise_var; measure noise_var directly
        noise_pow = np.mean(np.abs(noise) ** 2)
        measured_snrs.append(1.0 / noise_pow)  # Es=1

    mean_snr = np.mean(measured_snrs)
    mean_snr_db = 10 * np.log10(mean_snr)
    assert abs(mean_snr_db - target_snr_db) < 0.5, (
        f"Measured SNR {mean_snr_db:.2f} dB vs target {target_snr_db} dB")
