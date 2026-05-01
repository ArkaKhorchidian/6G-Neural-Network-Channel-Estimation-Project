CONFIG = {
    # OFDM Parameters
    "n_subcarriers": 64,
    "n_pilots": 8,
    "n_guard": 4,
    "cp_len": 16,
    "modulation": "QPSK",
    "n_ofdm_symbols": 14,

    # Channel Parameters
    "channel_model": "TDL-A",
    "delay_spread_ns": 30,
    "doppler_hz": 10,
    "sampling_rate_hz": 15.36e6,
    "snr_range_db": list(range(-10, 31, 2)),

    # Training Parameters
    "n_train_samples": 50000,
    "n_val_samples": 5000,
    "n_test_samples": 10000,
    "batch_size": 256,
    "learning_rate": 1e-3,
    "n_epochs": 100,
    "patience": 15,
    "snr_train_range_db": (-10, 30),

    # Paths
    "checkpoint_dir": "results/checkpoints/",
    "figures_dir": "results/figures/",
}
