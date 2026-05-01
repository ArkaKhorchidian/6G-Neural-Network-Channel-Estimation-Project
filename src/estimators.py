"""
Channel Estimators: LS (linear), LS (DFT), MMSE, Mismatched MMSE, and Neural Network.

All estimators share a common interface: receive rx_freq + pilot info, return H_est.
"""

import numpy as np
import torch

from src.pilots import (extract_pilot_observations, ls_interpolate,
                         dft_interpolate)


# ---------------------------------------------------------------------------
# LS — linear interpolation
# ---------------------------------------------------------------------------

def estimate_ls(rx_freq: np.ndarray, pilot_indices: np.ndarray,
                pilot_values: np.ndarray, n_subcarriers: int) -> np.ndarray:
    """
    Least-Squares estimator with linear interpolation.

    H_ls[pilot_k] = rx[pilot_k] / pilot_value[k],  then linearly interpolate.
    """
    H_pilots = extract_pilot_observations(rx_freq, pilot_indices, pilot_values)
    return ls_interpolate(H_pilots, pilot_indices, n_subcarriers)


# ---------------------------------------------------------------------------
# LS — DFT-based interpolation (stronger classical baseline)
# ---------------------------------------------------------------------------

def estimate_ls_dft(rx_freq: np.ndarray, pilot_indices: np.ndarray,
                    pilot_values: np.ndarray, n_subcarriers: int,
                    n_delay_taps: int = None) -> np.ndarray:
    """
    Least-Squares estimator with DFT (minimum-energy) interpolation.

    Models the channel as a sparse CIR and fits it in the delay domain using
    the pilot observations, then evaluates at all subcarriers. Significantly
    outperforms linear interpolation, especially at band edges.

    Parameters
    ----------
    n_delay_taps : CIR length assumption (defaults to n_pilots // 2)
    """
    H_pilots = extract_pilot_observations(rx_freq, pilot_indices, pilot_values)
    return dft_interpolate(H_pilots, pilot_indices, n_subcarriers, n_delay_taps)


# ---------------------------------------------------------------------------
# Covariance matrix (used by MMSE variants)
# ---------------------------------------------------------------------------

def compute_R_HH(tdl_profile: dict, delay_spread_ns: float,
                 sampling_rate: float, n_subcarriers: int) -> np.ndarray:
    """
    Analytically compute the frequency-domain channel covariance matrix.

    R[k, l] = Σ_i  p_i · exp(-j2π(k-l)τ_i / N)

    where p_i and τ_i are the power and (scaled, sample-domain) delay of tap i.

    Parameters
    ----------
    tdl_profile    : dict with 'delays_ns' (normalised) and 'powers_db'
    delay_spread_ns: RMS delay spread to scale normalised delays [ns]
    sampling_rate  : sampling rate [Hz]
    n_subcarriers  : FFT size N

    Returns
    -------
    R_HH : (N, N) complex covariance matrix
    """
    delays_norm = np.array(tdl_profile["delays_ns"], dtype=float)
    powers_db   = np.array(tdl_profile["powers_db"], dtype=float)

    delays_ns     = delays_norm * delay_spread_ns
    # Round to integer samples — must match generate_tdl_channel which uses
    # np.round().astype(int).  Using fractional delays here creates a covariance
    # mismatch that degrades MMSE at high SNR relative to DFT interpolation.
    delay_samples = np.round(delays_ns * 1e-9 * sampling_rate)

    powers_lin = 10 ** (powers_db / 10.0)
    powers_lin /= powers_lin.sum()

    N    = n_subcarriers
    k    = np.arange(N)
    diff = k[:, np.newaxis] - k[np.newaxis, :]   # (N, N)

    R = np.zeros((N, N), dtype=complex)
    for p_i, tau_i in zip(powers_lin, delay_samples):
        R += p_i * np.exp(-1j * 2 * np.pi * diff * tau_i / N)
    return R


# ---------------------------------------------------------------------------
# MMSE — oracle (knows true R_HH)
# ---------------------------------------------------------------------------

def estimate_mmse(rx_freq: np.ndarray, pilot_indices: np.ndarray,
                  pilot_values: np.ndarray, n_subcarriers: int,
                  snr_db: float, R_HH: np.ndarray) -> np.ndarray:
    """
    MMSE (Wiener filter) estimator using the true channel covariance.

    H_mmse = R_hp · (R_pp + σ²I)^{-1} · H_ls_pilots

    This is the oracle MMSE — it requires exact knowledge of R_HH, which
    is only available analytically from the TDL profile. In practice this
    knowledge is unavailable or estimated imperfectly (see estimate_mmse_mismatched).

    Parameters
    ----------
    snr_db : operating SNR in dB (determines σ² = 1/SNR)
    R_HH   : channel covariance, shape (N, N) — must match the actual channel
    """
    H_pilots_ls = extract_pilot_observations(rx_freq, pilot_indices, pilot_values)
    sigma2 = 1.0 / (10 ** (snr_db / 10.0))

    R_hp = R_HH[:, pilot_indices]
    R_pp = R_HH[np.ix_(pilot_indices, pilot_indices)]
    A    = R_pp + sigma2 * np.eye(len(pilot_indices))
    return R_hp @ np.linalg.solve(A, H_pilots_ls)


# ---------------------------------------------------------------------------
# MMSE — mismatched (uses wrong R_HH, e.g. wrong TDL profile)
# ---------------------------------------------------------------------------

def estimate_mmse_mismatched(rx_freq: np.ndarray, pilot_indices: np.ndarray,
                              pilot_values: np.ndarray, n_subcarriers: int,
                              snr_db: float, R_HH_wrong: np.ndarray) -> np.ndarray:
    """
    Mismatched MMSE estimator: applies the Wiener filter with a covariance
    matrix computed from the *wrong* TDL profile.

    This models the realistic scenario where the base station estimates channel
    statistics from a different environment than the actual deployment. The NN
    is robust to this mismatch; the mismatched MMSE is not.

    Identical implementation to estimate_mmse — the distinction is in what
    R_HH is passed in, not in the computation.
    """
    return estimate_mmse(rx_freq, pilot_indices, pilot_values,
                         n_subcarriers, snr_db, R_HH_wrong)


# ---------------------------------------------------------------------------
# NN wrapper (handles both FC and CNN architectures)
# ---------------------------------------------------------------------------

class NNEstimator:
    """
    Unified inference wrapper for ChannelEstimatorNet (FC) and
    ChannelEstimatorCNN (CNN).

    Both architectures are called the same way: pass H_pilots; the wrapper
    internally computes the DFT-interpolated LS estimate for the CNN path.
    """

    def __init__(self, model, device: str = "cpu", arch: str = "fc",
                 pilot_indices: np.ndarray = None, n_subcarriers: int = None):
        self.model  = model
        self.device = device
        self.arch   = arch
        self.pilot_indices  = pilot_indices   # needed for CNN path
        self.n_subcarriers  = n_subcarriers

        self.model.eval()
        self.model.to(device)

    def estimate(self, H_pilots: np.ndarray) -> np.ndarray:
        """
        Run channel estimation from noisy pilot observations.

        Parameters
        ----------
        H_pilots : complex, shape (n_pilots,)

        Returns
        -------
        H_est : complex, shape (n_subcarriers,)
        """
        scale = np.mean(np.abs(H_pilots)) + 1e-10
        H_norm = H_pilots / scale

        if self.arch == "fc":
            x = np.concatenate([H_norm.real, H_norm.imag]).astype(np.float32)
            x_t = torch.from_numpy(x).unsqueeze(0).to(self.device)
            with torch.no_grad():
                y_t = self.model(x_t).squeeze(0).cpu().numpy()
            N = len(y_t) // 2
            return (y_t[:N] + 1j * y_t[N:]) * scale

        else:  # cnn
            assert self.pilot_indices is not None and self.n_subcarriers is not None
            N = self.n_subcarriers
            H_dft = dft_interpolate(H_pilots, self.pilot_indices, N) / scale
            x = np.stack([H_dft.real, H_dft.imag], axis=0).astype(np.float32)
            x_t = torch.from_numpy(x).unsqueeze(0).to(self.device)
            with torch.no_grad():
                y_t = self.model(x_t).squeeze(0).cpu().numpy()   # (2, N)
            return (y_t[0] + 1j * y_t[1]) * scale
