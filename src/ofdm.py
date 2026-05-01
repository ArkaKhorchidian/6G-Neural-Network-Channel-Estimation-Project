"""
OFDM Modulator/Demodulator

Gray-coded QAM constellations, IFFT/FFT-based OFDM, cyclic prefix, and ZF equalization.
"""

import numpy as np


# ---------------------------------------------------------------------------
# Constellation maps (Gray-coded, unit average power)
# ---------------------------------------------------------------------------

def _build_qpsk():
    """QPSK: 4 points at (±1 ±1j)/sqrt(2), Gray coded."""
    # bit patterns 00,01,11,10 -> quadrants
    bits_to_sym = {
        (0, 0): ( 1 + 1j),
        (0, 1): ( 1 - 1j),
        (1, 1): (-1 - 1j),
        (1, 0): (-1 + 1j),
    }
    norm = np.sqrt(2)
    return {k: v / norm for k, v in bits_to_sym.items()}


def _build_qam(M):
    """Build M-QAM Gray-coded constellation (M must be a perfect square power of 2)."""
    sqrtM = int(np.sqrt(M))
    bits_per_axis = int(np.log2(sqrtM))

    # Gray code for one axis
    def gray(n):
        return n ^ (n >> 1)

    # Build 1D PAM axis: levels -(sqrtM-1), -(sqrtM-3), ..., +(sqrtM-1)
    pam = np.array([-(sqrtM - 1) + 2 * i for i in range(sqrtM)], dtype=float)

    sym_map = {}
    for i in range(sqrtM):        # I (real) index
        for q in range(sqrtM):    # Q (imag) index
            ibits = tuple(int(b) for b in format(gray(i), f'0{bits_per_axis}b'))
            qbits = tuple(int(b) for b in format(gray(q), f'0{bits_per_axis}b'))
            bits = ibits + qbits
            sym_map[bits] = pam[i] + 1j * pam[q]

    # Normalize to unit average power
    avg_power = np.mean([abs(v)**2 for v in sym_map.values()])
    norm = np.sqrt(avg_power)
    return {k: v / norm for k, v in sym_map.items()}


_CONSTELLATIONS = {
    'QPSK':   _build_qpsk(),
    '16QAM':  _build_qam(16),
    '64QAM':  _build_qam(64),
    '256QAM': _build_qam(256),
}

# Pre-compute reverse map (symbol -> bits) and point arrays for fast demod
_POINTS = {}    # scheme -> complex array of constellation points
_LABELS = {}    # scheme -> array of bit-tuples (same order as _POINTS)

for _scheme, _smap in _CONSTELLATIONS.items():
    _keys = list(_smap.keys())
    _LABELS[_scheme] = _keys
    _POINTS[_scheme] = np.array([_smap[k] for k in _keys])


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def modulate_bits(bits: np.ndarray, scheme: str) -> np.ndarray:
    """
    Map bits to complex constellation symbols (Gray-coded).

    Parameters
    ----------
    bits : np.ndarray, shape (n_bits,), dtype int
    scheme : str — 'QPSK', '16QAM', '64QAM', '256QAM'

    Returns
    -------
    symbols : np.ndarray, shape (n_symbols,), complex
    """
    scheme = scheme.upper()
    smap = _CONSTELLATIONS[scheme]
    bits_per_sym = len(next(iter(smap)))
    n_sym = len(bits) // bits_per_sym
    bits = bits[:n_sym * bits_per_sym].reshape(n_sym, bits_per_sym)
    symbols = np.array([smap[tuple(row)] for row in bits], dtype=complex)
    return symbols


def demodulate_symbols(symbols: np.ndarray, scheme: str) -> np.ndarray:
    """
    Hard-decision demodulation via nearest-neighbor search.

    Parameters
    ----------
    symbols : np.ndarray, shape (n_symbols,), complex
    scheme : str

    Returns
    -------
    bits : np.ndarray, shape (n_bits,), int
    """
    scheme = scheme.upper()
    points = _POINTS[scheme]    # (M,) complex
    labels = _LABELS[scheme]    # list of bit tuples

    # Vectorized nearest-neighbor: compute distances for all symbols at once
    # symbols shape (N,), points shape (M,) -> diff shape (N, M)
    diff = symbols[:, np.newaxis] - points[np.newaxis, :]   # (N, M)
    nearest = np.argmin(np.abs(diff)**2, axis=1)            # (N,)
    bits = np.array([b for idx in nearest for b in labels[idx]], dtype=np.int8)
    return bits


def ofdm_modulate(symbols: np.ndarray, pilot_indices: np.ndarray,
                  pilot_values: np.ndarray, n_subcarriers: int,
                  cp_len: int, n_guard: int) -> np.ndarray:
    """
    Full OFDM modulation for one OFDM symbol.

    1. Place data symbols and pilots onto subcarrier grid (guards are zero)
    2. Apply IFFT (normalized by 1/sqrt(N))
    3. Prepend cyclic prefix

    Parameters
    ----------
    symbols      : data symbols, shape (n_data,)
    pilot_indices: pilot subcarrier indices, shape (n_pilots,)
    pilot_values : pilot symbols, shape (n_pilots,)
    n_subcarriers: FFT size (N)
    cp_len       : cyclic prefix length
    n_guard      : guard subcarriers on each side

    Returns
    -------
    tx : time-domain signal, shape (n_subcarriers + cp_len,)
    """
    freq = np.zeros(n_subcarriers, dtype=complex)

    # Active subcarrier indices (excluding guards)
    active = np.arange(n_guard, n_subcarriers - n_guard)

    # Remove pilot indices from active to get data indices
    pilot_set = set(pilot_indices.tolist())
    data_indices = np.array([i for i in active if i not in pilot_set])

    assert len(symbols) == len(data_indices), (
        f"Symbol count {len(symbols)} != data subcarrier count {len(data_indices)}")

    freq[data_indices] = symbols
    freq[pilot_indices] = pilot_values

    # IFFT normalized by 1/sqrt(N)
    time = np.fft.ifft(freq) * np.sqrt(n_subcarriers)

    # Prepend CP
    tx = np.concatenate([time[-cp_len:], time])
    return tx


def ofdm_demodulate(rx_signal: np.ndarray, cp_len: int,
                    n_subcarriers: int) -> np.ndarray:
    """
    Full OFDM demodulation for one OFDM symbol.

    1. Strip cyclic prefix
    2. Apply FFT (normalized by 1/sqrt(N))

    Parameters
    ----------
    rx_signal    : received time-domain signal, shape (n_subcarriers + cp_len,)
    cp_len       : cyclic prefix length
    n_subcarriers: FFT size

    Returns
    -------
    freq : frequency-domain received symbols, shape (n_subcarriers,)
    """
    # Strip CP
    time = rx_signal[cp_len:]
    # FFT normalized by 1/sqrt(N)
    freq = np.fft.fft(time) / np.sqrt(n_subcarriers)
    return freq


def equalize(rx_symbols: np.ndarray, H_est: np.ndarray,
             data_indices: np.ndarray) -> np.ndarray:
    """
    Zero-forcing equalization.

    Parameters
    ----------
    rx_symbols  : full received frequency-domain signal, shape (n_subcarriers,)
    H_est       : estimated channel, shape (n_subcarriers,)
    data_indices: indices of data subcarriers

    Returns
    -------
    eq_symbols : equalized data symbols, shape (n_data,)
    """
    return rx_symbols[data_indices] / H_est[data_indices]
