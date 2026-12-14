"""
3GPP TDL Channel Models (TR 38.901)

Generates time-varying multipath fading channels using Jake's sum-of-sinusoids model.
"""

import numpy as np

# ---------------------------------------------------------------------------
# 3GPP TDL profiles (normalized delays × delay_spread_ns = actual delay in ns)
# ---------------------------------------------------------------------------

TDL_A = {
    "delays_ns": [0, 0.3819, 0.4025, 0.5868, 0.4610, 0.5375, 0.6708,
                  0.5750, 0.7618, 1.5375, 1.8978, 2.2242, 2.1718, 2.4942,
                  2.5119, 3.0582, 4.0810, 4.4579, 4.5695, 4.7966, 5.0066,
                  5.3043, 9.6586],
    "powers_db": [-13.4, 0, -2.2, -4, -6, -8.2, -9.9, -10.5, -7.5, -15.9,
                  -6.6, -16.7, -12.4, -15.2, -10.8, -11.3, -12.7, -16.2,
                  -18.3, -18.9, -16.6, -19.9, -29.7],
    "k_factor": None,
}

# TDL-B from 3GPP TR 38.901 Table 7.7.2-2
TDL_B = {
    "delays_ns": [0, 0.1072, 0.2155, 0.2095, 0.2870, 0.2986, 0.3752,
                  0.5055, 0.3681, 0.3697, 0.5700, 0.5283, 1.1021, 1.2756,
                  1.5474, 1.7842, 2.0169, 2.8294, 3.0219, 3.6187, 4.1067,
                  4.2790, 4.7834],
    "powers_db": [0, -2.2, -4.0, -3.2, -9.8, -1.2, -3.4, -5.2, -7.6,
                  -3.0, -8.9, -9.0, -4.8, -5.7, -7.5, -1.9, -7.6, -12.2,
                  -9.8, -11.4, -14.9, -9.2, -11.3],
    "k_factor": None,
}

# TDL-C from 3GPP TR 38.901 Table 7.7.2-3
TDL_C = {
    "delays_ns": [0, 0.2099, 0.2219, 0.2329, 0.2176, 0.6366, 0.6448,
                  0.6560, 0.6584, 0.7935, 0.8213, 0.9336, 1.2285, 1.3083,
                  2.1704, 2.7105, 4.2589, 4.6003, 5.4902, 5.6077, 6.3065,
                  6.6374, 7.0427, 8.6523],
    "powers_db": [-4.4, -1.2, -3.5, -5.2, -2.5, 0, -2.2, -3.9, -7.4,
                  -7.1, -10.7, -11.1, -5.1, -6.8, -8.7, -13.2, -13.9,
                  -13.9, -15.8, -17.1, -16.0, -15.7, -21.6, -22.8],
    "k_factor": None,
}

_PROFILES = {
    "TDL-A": TDL_A,
    "TDL-B": TDL_B,
    "TDL-C": TDL_C,
}

N_OSC = 20  # Number of oscillators in Jake's model


def generate_tdl_channel(profile: str, delay_spread_ns: float,
                         doppler_hz: float, sampling_rate: float,
                         n_samples: int, n_realizations: int = 1,
                         rng: np.random.Generator = None) -> np.ndarray:
    """
    Generate TDL channel impulse responses using Jake's sum-of-sinusoids model.

    Parameters
    ----------
    profile         : 'TDL-A', 'TDL-B', or 'TDL-C'
    delay_spread_ns : RMS delay spread in nanoseconds
    doppler_hz      : maximum Doppler frequency in Hz
    sampling_rate   : sampling rate in Hz
    n_samples       : number of time samples per realization (use 1 for block fading)
    n_realizations  : number of independent channel realizations
    rng             : optional numpy random Generator for reproducibility

    Returns
    -------
    h : complex np.ndarray, shape (n_realizations, n_delay_taps)
        Each row is an independent CIR realization (block-fading: one snapshot).
    """
    if rng is None:
        rng = np.random.default_rng()

    tdl = _PROFILES[profile]
    delays_norm = np.array(tdl["delays_ns"], dtype=float)
    powers_db = np.array(tdl["powers_db"], dtype=float)

    # Scale normalized delays by desired RMS delay spread
    delays_ns = delays_norm * delay_spread_ns
    # Convert to samples
    delay_samples = delays_ns * 1e-9 * sampling_rate
    delay_sample_int = np.round(delay_samples).astype(int)

    # Linear powers (normalize so total power = 1)
    powers_lin = 10 ** (powers_db / 10.0)
    powers_lin /= powers_lin.sum()

    max_delay = int(delay_sample_int.max()) + 1
    n_taps = len(delay_sample_int)

    h = np.zeros((n_realizations, max_delay), dtype=complex)

    # Jake's model: generate one time snapshot per realization
    # θ_n = 2π n / N_osc for n = 0, ..., N_osc-1
    n_idx = np.arange(N_OSC)
    theta = 2 * np.pi * n_idx / N_OSC  # (N_OSC,)

    # Time instant t=0 (block fading — single snapshot)
    t = 0.0

    for tap_idx in range(n_taps):
        tap_power = powers_lin[tap_idx]
        amp = np.sqrt(tap_power / N_OSC)
        delay_samp = delay_sample_int[tap_idx]

        # Independent random phases for each realization and each oscillator
        phi = rng.uniform(0, 2 * np.pi, size=(n_realizations, N_OSC))

        # Jake's model: sum over oscillators
        # h_l = amp * sum_n exp(j*(2π*f_d*cos(θ_n)*t + φ_n))
        phase = 2 * np.pi * doppler_hz * np.cos(theta)[np.newaxis, :] * t + phi
        tap_h = amp * np.sum(np.exp(1j * phase), axis=1)  # (n_realizations,)

        h[:, delay_samp] += tap_h

    return h


def cir_to_ofdm_channel(h: np.ndarray, n_subcarriers: int,
                         cp_len: int) -> np.ndarray:
    """
    Convert CIR to frequency-domain channel matrix H via FFT.

    Assumes block fading (time-invariant within one OFDM symbol).

    Parameters
    ----------
    h            : CIR, shape (n_realizations, n_delay_taps)
    n_subcarriers: FFT size N
    cp_len       : cyclic prefix length (must be >= max delay in taps)

    Returns
    -------
    H : complex np.ndarray, shape (n_realizations, n_subcarriers)
    """
    n_real, n_taps = h.shape
    assert n_taps <= cp_len, (
        f"Max channel delay ({n_taps} samples) exceeds CP length ({cp_len}). "
        "ISI will occur — increase CP or reduce delay spread.")

    # Zero-pad to n_subcarriers and take FFT
    h_padded = np.zeros((n_real, n_subcarriers), dtype=complex)
    h_padded[:, :n_taps] = h
    H = np.fft.fft(h_padded, n=n_subcarriers, axis=1)
    return H


def apply_channel(tx_signal: np.ndarray, h: np.ndarray,
                  snr_db: float,
                  rng: np.random.Generator = None) -> np.ndarray:
    """
    Convolve tx_signal with CIR h and add AWGN at specified SNR.

    SNR is defined as Es/N0 per active subcarrier.

    Parameters
    ----------
    tx_signal : time-domain signal, shape (n_samples,)
    h         : channel impulse response, shape (n_delay_taps,)  [single realization]
    snr_db    : signal-to-noise ratio in dB
    n_guard   : number of guard subcarriers on each side (used for power calc)
    rng       : optional numpy random Generator

    Returns
    -------
    rx_signal : received signal, same shape as tx_signal
    """
    if rng is None:
        rng = np.random.default_rng()

    # Convolve and trim to original length
    rx = np.convolve(tx_signal, h)[:len(tx_signal)]

    # SNR = Es/N0 per active subcarrier, Es=1 (unit-power constellations)
    # → N0 = noise variance per complex sample = 1/snr_lin
    snr_lin = 10 ** (snr_db / 10.0)
    noise_var = 1.0 / snr_lin

    # Complex AWGN: real and imag each ~ N(0, noise_var/2)
    noise = np.sqrt(noise_var / 2) * (rng.standard_normal(len(rx)) +
                                       1j * rng.standard_normal(len(rx)))
    return rx + noise
