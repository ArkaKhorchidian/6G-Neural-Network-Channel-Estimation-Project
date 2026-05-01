"""Unit tests for OFDM pipeline."""

import numpy as np
import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.ofdm import (modulate_bits, demodulate_symbols,
                       ofdm_modulate, ofdm_demodulate, equalize)
from src.pilots import get_pilot_indices, get_data_indices


N = 64
CP = 16
N_GUARD = 4
N_PILOTS = 8
SCHEMES = ["QPSK", "16QAM", "64QAM", "256QAM"]


def _make_pilot_setup():
    pilot_idx = get_pilot_indices(N, N_GUARD, N_PILOTS, pattern="comb")
    data_idx  = get_data_indices(N, N_GUARD, pilot_idx)
    pilot_val = np.ones(N_PILOTS, dtype=complex)
    return pilot_idx, data_idx, pilot_val


# ---------------------------------------------------------------------------
# Constellation tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("scheme", SCHEMES)
def test_constellation_unit_power(scheme):
    """E[|s|^2] ≈ 1 for all modulation schemes."""
    bits_per_sym = {"QPSK": 2, "16QAM": 4, "64QAM": 6, "256QAM": 8}[scheme]
    rng = np.random.default_rng(0)
    n_sym = 10000
    bits = rng.integers(0, 2, size=n_sym * bits_per_sym).astype(np.int8)
    syms = modulate_bits(bits, scheme)
    power = np.mean(np.abs(syms) ** 2)
    assert abs(power - 1.0) < 0.05, f"{scheme} power = {power:.4f}"


@pytest.mark.parametrize("scheme", SCHEMES)
def test_moddemod_roundtrip(scheme):
    """Modulate then demodulate with no noise returns the original bits."""
    bits_per_sym = {"QPSK": 2, "16QAM": 4, "64QAM": 6, "256QAM": 8}[scheme]
    rng = np.random.default_rng(1)
    n_sym = 200
    bits = rng.integers(0, 2, size=n_sym * bits_per_sym).astype(np.int8)
    syms = modulate_bits(bits, scheme)
    bits_rx = demodulate_symbols(syms, scheme)
    np.testing.assert_array_equal(bits, bits_rx)


# ---------------------------------------------------------------------------
# OFDM round-trip (perfect channel)
# ---------------------------------------------------------------------------

def test_ofdm_roundtrip_perfect_channel():
    """OFDM modulate -> perfect channel (H=1) -> demodulate -> equalize recovers symbols."""
    rng = np.random.default_rng(2)
    pilot_idx, data_idx, pilot_val = _make_pilot_setup()
    n_data = len(data_idx)

    bits = rng.integers(0, 2, size=n_data * 2).astype(np.int8)
    tx_syms = modulate_bits(bits, "QPSK")

    tx = ofdm_modulate(tx_syms, pilot_idx, pilot_val, N, CP, N_GUARD)
    rx_freq = ofdm_demodulate(tx, CP, N)  # no channel impairment

    # Perfect channel: H = 1 everywhere
    H_perfect = np.ones(N, dtype=complex)
    eq_syms = equalize(rx_freq, H_perfect, data_idx)

    # Demodulate
    bits_rx = demodulate_symbols(eq_syms, "QPSK")
    np.testing.assert_array_equal(bits, bits_rx[:len(bits)])


def test_cp_prepended_correctly():
    """Cyclic prefix is the last CP samples of the OFDM symbol."""
    pilot_idx, data_idx, pilot_val = _make_pilot_setup()
    n_data = len(data_idx)
    rng = np.random.default_rng(3)
    syms = modulate_bits(rng.integers(0, 2, n_data * 2, dtype=np.int8), "QPSK")
    tx = ofdm_modulate(syms, pilot_idx, pilot_val, N, CP, N_GUARD)

    assert len(tx) == N + CP
    # CP = last CP samples of the IFFT output
    ifft_part = tx[CP:]
    np.testing.assert_allclose(tx[:CP], ifft_part[-CP:], atol=1e-10)


def test_cp_stripped_correctly():
    """ofdm_demodulate removes exactly CP samples from the front."""
    rng = np.random.default_rng(4)
    pilot_idx, data_idx, pilot_val = _make_pilot_setup()
    n_data = len(data_idx)
    syms = modulate_bits(rng.integers(0, 2, n_data * 2, dtype=np.int8), "QPSK")
    tx = ofdm_modulate(syms, pilot_idx, pilot_val, N, CP, N_GUARD)
    freq = ofdm_demodulate(tx, CP, N)
    assert freq.shape == (N,)


def test_guard_subcarriers_are_zero():
    """Guard (edge) subcarriers are zero in the frequency domain after modulation."""
    pilot_idx, data_idx, pilot_val = _make_pilot_setup()
    n_data = len(data_idx)
    rng = np.random.default_rng(5)
    syms = modulate_bits(rng.integers(0, 2, n_data * 2, dtype=np.int8), "QPSK")
    tx = ofdm_modulate(syms, pilot_idx, pilot_val, N, CP, N_GUARD)
    # Reconstruct freq domain (no channel)
    freq = ofdm_demodulate(tx, CP, N)
    # Guard bands: first N_GUARD and last N_GUARD subcarriers should be ~0
    np.testing.assert_allclose(freq[:N_GUARD],   np.zeros(N_GUARD), atol=1e-9)
    np.testing.assert_allclose(freq[-N_GUARD:],  np.zeros(N_GUARD), atol=1e-9)
