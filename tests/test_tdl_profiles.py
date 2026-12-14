"""TDL profiles must match 3GPP TR 38.901 Tables 7.7.2-1..3."""

import numpy as np
import pytest

from src.channel import _PROFILES, generate_tdl_channel


def _rms_delay_spread(profile):
    d = np.asarray(profile["delays_ns"], dtype=float)
    p = 10 ** (np.asarray(profile["powers_db"], dtype=float) / 10)
    p /= p.sum()
    mean = np.sum(p * d)
    return np.sqrt(np.sum(p * d**2) - mean**2)


@pytest.mark.parametrize("name,n_taps", [("TDL-A", 23), ("TDL-B", 23), ("TDL-C", 24)])
def test_tap_count(name, n_taps):
    prof = _PROFILES[name]
    assert len(prof["delays_ns"]) == n_taps
    assert len(prof["powers_db"]) == n_taps


@pytest.mark.parametrize("name", ["TDL-A", "TDL-B", "TDL-C"])
def test_normalised_rms_delay_spread_is_one(name):
    # The 38.901 tables are normalised so that the RMS delay spread is 1;
    # scaling by delay_spread_ns then gives the requested DS.
    assert _rms_delay_spread(_PROFILES[name]) == pytest.approx(1.0, abs=1e-3)


def test_tdl_b_last_tap():
    prof = _PROFILES["TDL-B"]
    assert prof["delays_ns"][-1] == pytest.approx(4.7834)
    assert prof["powers_db"][-1] == pytest.approx(-11.3)


def test_tdl_b_channel_fits_in_cp():
    # 30 ns DS at 15.36 MHz: longest TDL-B tap is ~2.2 samples.
    h = generate_tdl_channel("TDL-B", 30, 10, 15.36e6, 1, 1,
                             rng=np.random.default_rng(0))
    assert h.shape[1] == 3
