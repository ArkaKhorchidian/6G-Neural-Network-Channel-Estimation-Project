"""
Pilot Grid Generation and Extraction

Defines pilot placement, data subcarrier indices, and pilot-based channel observations.
"""

import numpy as np


def get_pilot_indices(n_subcarriers: int, n_guard: int,
                      n_pilots: int, pattern: str = "comb") -> np.ndarray:
    """
    Generate pilot subcarrier indices.

    Parameters
    ----------
    n_subcarriers : total FFT size
    n_guard       : guard subcarriers on each side (both edges zeroed)
    n_pilots      : number of pilot subcarriers
    pattern       : 'comb' (uniformly spaced) or 'block' (first active subcarriers)

    Returns
    -------
    pilot_indices : shape (n_pilots,), integer indices into [0, n_subcarriers)
    """
    active_start = n_guard
    active_end = n_subcarriers - n_guard
    n_active = active_end - active_start

    assert n_pilots <= n_active, (
        f"n_pilots ({n_pilots}) exceeds active subcarriers ({n_active})")

    if pattern == "comb":
        # Uniformly spaced pilots across active subcarriers
        spacing = n_active / n_pilots
        indices = np.array([int(active_start + i * spacing + spacing / 2)
                            for i in range(n_pilots)])
    elif pattern == "block":
        # First n_pilots active subcarriers
        indices = np.arange(active_start, active_start + n_pilots)
    else:
        raise ValueError(f"Unknown pilot pattern: {pattern}")

    return indices.astype(int)


def get_data_indices(n_subcarriers: int, n_guard: int,
                     pilot_indices: np.ndarray) -> np.ndarray:
    """
    Return indices of data-bearing subcarriers (active, non-pilot, non-guard).

    Parameters
    ----------
    n_subcarriers : total FFT size
    n_guard       : guard subcarriers on each side
    pilot_indices : pilot subcarrier indices

    Returns
    -------
    data_indices : shape (n_data,)
    """
    active = np.arange(n_guard, n_subcarriers - n_guard)
    pilot_set = set(pilot_indices.tolist())
    return np.array([i for i in active if i not in pilot_set], dtype=int)


def extract_pilot_observations(rx_freq: np.ndarray,
                                pilot_indices: np.ndarray,
                                pilot_values: np.ndarray) -> np.ndarray:
    """
    Divide received signal at pilot positions by known pilot values to get
    noisy channel estimates at pilot locations.

    Parameters
    ----------
    rx_freq      : received frequency-domain signal, shape (n_subcarriers,)
    pilot_indices: pilot subcarrier indices, shape (n_pilots,)
    pilot_values : known pilot symbols, shape (n_pilots,)

    Returns
    -------
    H_pilots : complex channel estimates at pilot positions, shape (n_pilots,)
    """
    return rx_freq[pilot_indices] / pilot_values


def ls_interpolate(H_pilots: np.ndarray, pilot_indices: np.ndarray,
                   n_subcarriers: int) -> np.ndarray:
    """
    Linear interpolation of pilot channel estimates across all subcarriers.

    Parameters
    ----------
    H_pilots      : channel estimates at pilot positions, shape (n_pilots,)
    pilot_indices : pilot subcarrier indices, shape (n_pilots,)
    n_subcarriers : total number of subcarriers

    Returns
    -------
    H_ls : interpolated channel, shape (n_subcarriers,)
    """
    all_indices = np.arange(n_subcarriers)
    H_ls_real = np.interp(all_indices, pilot_indices, H_pilots.real)
    H_ls_imag = np.interp(all_indices, pilot_indices, H_pilots.imag)
    return H_ls_real + 1j * H_ls_imag


def dft_interpolate(H_pilots: np.ndarray, pilot_indices: np.ndarray,
                    n_subcarriers: int, n_delay_taps: int = None) -> np.ndarray:
    """
    DFT-based (minimum-energy) channel interpolation.

    Models the channel as a sparse sum of L delay taps. Solves a least-squares
    problem in the delay domain using the K pilot observations, then evaluates
    the fitted model at all N subcarriers. This is the standard practical
    baseline in 3GPP and significantly outperforms linear interpolation.

    Algorithm
    ---------
    1. Build partial DFT matrix F_a[k,l] = exp(-j2π·p_k·l / N),
       shape (K, L), where p_k are pilot indices and l = 0,...,L-1
    2. Solve:  h_est = pinv(F_a) @ H_pilots   (LS in delay domain)
    3. Evaluate:  H_est[m] = sum_l h_est[l] · exp(-j2π·m·l / N)   for m=0,...,N-1

    Parameters
    ----------
    H_pilots     : noisy pilot channel observations, shape (n_pilots,)
    pilot_indices: pilot subcarrier indices, shape (n_pilots,)
    n_subcarriers: total FFT size N
    n_delay_taps : number of delay taps to fit (L). Defaults to n_pilots // 2,
                   which acts as a low-pass filter suppressing noise in the
                   delay domain.

    Returns
    -------
    H_dft : interpolated channel estimate, shape (n_subcarriers,)
    """
    n_p = len(pilot_indices)
    if n_delay_taps is None:
        # L = n_p // 2 keeps the system strongly overdetermined (K >> L), so the
        # lstsq solution acts as a low-pass filter suppressing pilot noise — the key
        # denoising benefit over plain linear LS.  For n_p=8: L=4, which covers all
        # significant TDL-A/B/C taps at 30 ns spread / 15.36 MHz (TDL-A max tap is
        # at sample 4, carrying only −29.7 dB = 0.1% of total power — negligible).
        n_delay_taps = max(n_p // 2, 2)

    # Partial DFT matrix at pilot positions: F_a[k, l] = exp(-j2π p_k l / N)
    l_idx = np.arange(n_delay_taps)
    F_a = np.exp(-1j * 2 * np.pi
                 * np.outer(pilot_indices, l_idx) / n_subcarriers)  # (K, L)

    # LS: h_est = (F_a^H F_a)^{-1} F_a^H H_pilots
    h_est, _, _, _ = np.linalg.lstsq(F_a, H_pilots, rcond=None)    # (L,)

    # Evaluate at all N subcarriers
    m_idx = np.arange(n_subcarriers)
    F_full = np.exp(-1j * 2 * np.pi
                    * np.outer(m_idx, l_idx) / n_subcarriers)       # (N, L)
    return F_full @ h_est                                           # (N,)
