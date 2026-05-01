"""Unit tests for channel estimators (LS, DFT-LS, MMSE, mismatched MMSE, NN)."""

import numpy as np
import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.channel import generate_tdl_channel, cir_to_ofdm_channel, _PROFILES
from src.pilots import get_pilot_indices, get_data_indices, extract_pilot_observations
from src.ofdm import ofdm_modulate, ofdm_demodulate
from src.estimators import (estimate_ls, estimate_ls_dft,
                              estimate_mmse, estimate_mmse_mismatched,
                              compute_R_HH, NNEstimator)
from src.evaluate import compute_nmse
from src.model import ChannelEstimatorNet, ChannelEstimatorCNN

N = 64
CP = 16
N_GUARD = 4
N_PILOTS = 8
FS = 15.36e6
DELAY_NS = 30
DOPPLER = 10
PROFILE = "TDL-A"


def _pilot_setup():
    pi  = get_pilot_indices(N, N_GUARD, N_PILOTS, pattern="comb")
    pv  = np.ones(N_PILOTS, dtype=complex)
    di  = get_data_indices(N, N_GUARD, pi)
    return pi, pv, di


def _simulate(snr_db, rng):
    pi, pv, di = _pilot_setup()
    h = generate_tdl_channel(PROFILE, DELAY_NS, DOPPLER, FS,
                              n_samples=1, n_realizations=1, rng=rng)
    H_true = cir_to_ofdm_channel(h, N, CP)[0]

    tx = ofdm_modulate(np.zeros(len(di), dtype=complex), pi, pv, N, CP, N_GUARD)
    rx_conv = np.convolve(tx, h[0])[:len(tx)]
    noise_var = 1.0 / (10 ** (snr_db / 10.0))
    noise = np.sqrt(noise_var / 2) * (
        rng.standard_normal(len(rx_conv)) + 1j * rng.standard_normal(len(rx_conv)))
    rx_freq = ofdm_demodulate(rx_conv + noise, CP, N)
    return rx_freq, H_true, pi, pv


# ---------------------------------------------------------------------------

def test_compute_nmse_zero():
    H = np.random.randn(N) + 1j * np.random.randn(N)
    assert compute_nmse(H, H) == pytest.approx(0.0, abs=1e-12)


def test_ls_high_snr_nmse():
    """At SNR=30 dB, LS NMSE should be below −20 dB."""
    rng = np.random.default_rng(20)
    active = np.arange(N_GUARD, N - N_GUARD)
    nmse_list = []
    for _ in range(200):
        rx_freq, H_true, pi, pv = _simulate(30.0, rng)
        H_ls = estimate_ls(rx_freq, pi, pv, N)
        nmse_list.append(compute_nmse(H_true[active], H_ls[active]))
    assert 10 * np.log10(np.mean(nmse_list)) < -20.0


def test_dft_ls_better_than_linear_ls():
    """DFT-based LS should have lower NMSE than linear interpolation."""
    rng = np.random.default_rng(25)
    active = np.arange(N_GUARD, N - N_GUARD)
    nmse_lin, nmse_dft = [], []
    for _ in range(200):
        rx_freq, H_true, pi, pv = _simulate(10.0, rng)
        nmse_lin.append(compute_nmse(H_true[active], estimate_ls(rx_freq, pi, pv, N)[active]))
        nmse_dft.append(compute_nmse(H_true[active], estimate_ls_dft(rx_freq, pi, pv, N)[active]))
    assert np.mean(nmse_dft) < np.mean(nmse_lin), \
        "DFT-LS should outperform linear LS"


def test_mmse_leq_ls_nmse():
    """Oracle MMSE NMSE ≤ LS NMSE (Wiener filter optimality)."""
    rng = np.random.default_rng(21)
    R_HH = compute_R_HH(_PROFILES[PROFILE], DELAY_NS, FS, N)
    active = np.arange(N_GUARD, N - N_GUARD)
    nmse_ls, nmse_mmse = [], []
    for _ in range(200):
        rx_freq, H_true, pi, pv = _simulate(5.0, rng)
        nmse_ls.append(compute_nmse(H_true[active], estimate_ls(rx_freq, pi, pv, N)[active]))
        nmse_mmse.append(compute_nmse(H_true[active],
                                       estimate_mmse(rx_freq, pi, pv, N, 5.0, R_HH)[active]))
    avg_ls   = 10 * np.log10(np.mean(nmse_ls))
    avg_mmse = 10 * np.log10(np.mean(nmse_mmse))
    assert avg_mmse <= avg_ls + 0.5, \
        f"MMSE ({avg_mmse:.2f} dB) > LS ({avg_ls:.2f} dB)"


def test_mismatched_mmse_worse_than_oracle():
    """Mismatched MMSE (wrong R_HH) should be worse than oracle MMSE."""
    rng = np.random.default_rng(26)
    R_oracle   = compute_R_HH(_PROFILES["TDL-A"], DELAY_NS, FS, N)
    R_mismatch = compute_R_HH(_PROFILES["TDL-B"], DELAY_NS, FS, N)
    active = np.arange(N_GUARD, N - N_GUARD)
    nmse_ora, nmse_mm = [], []
    for _ in range(200):
        rx_freq, H_true, pi, pv = _simulate(10.0, rng)
        nmse_ora.append(compute_nmse(H_true[active],
            estimate_mmse(rx_freq, pi, pv, N, 10.0, R_oracle)[active]))
        nmse_mm.append(compute_nmse(H_true[active],
            estimate_mmse_mismatched(rx_freq, pi, pv, N, 10.0, R_mismatch)[active]))
    assert np.mean(nmse_mm) >= np.mean(nmse_ora) * 0.9, \
        "Mismatched MMSE should not significantly outperform oracle MMSE"


def test_nn_fc_estimator_output_shape():
    """NNEstimator (FC) returns shape (N,) complex."""
    model = ChannelEstimatorNet(n_pilots=N_PILOTS, n_subcarriers=N)
    nn_est = NNEstimator(model, device="cpu", arch="fc")
    rng = np.random.default_rng(22)
    rx_freq, _, pi, pv = _simulate(10.0, rng)
    H_est = nn_est.estimate(extract_pilot_observations(rx_freq, pi, pv))
    assert H_est.shape == (N,) and np.iscomplexobj(H_est)


def test_nn_cnn_estimator_output_shape():
    """NNEstimator (CNN) returns shape (N,) complex."""
    pi = get_pilot_indices(N, N_GUARD, N_PILOTS, "comb")
    model = ChannelEstimatorCNN(n_subcarriers=N)
    nn_est = NNEstimator(model, device="cpu", arch="cnn",
                         pilot_indices=pi, n_subcarriers=N)
    rng = np.random.default_rng(23)
    rx_freq, _, _, pv = _simulate(10.0, rng)
    H_est = nn_est.estimate(extract_pilot_observations(rx_freq, pi, pv))
    assert H_est.shape == (N,) and np.iscomplexobj(H_est)
