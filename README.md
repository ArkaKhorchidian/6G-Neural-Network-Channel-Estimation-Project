# 6G Neural Network Channel Estimation

Neural network-based channel estimation for OFDM systems, benchmarked against LS and MMSE baselines under 3GPP TDL channel models.

**Course:** ELEN E6771 — 5G & NextG Programmable Networks, Columbia University

---

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Usage

### Train

```bash
python scripts/run_training.py [--arch fc|cnn] [--channel TDL-A] [--mixed-tdl] [--epochs 100] [--seed 42]
```

Generates 50k training pairs, trains the selected network (`fc` by default), and saves:
- `results/checkpoints/best_model_<arch>.pt` (e.g. `best_model_fc.pt`)
- `results/figures/training_curves_<arch>.png`

### Evaluate

```bash
python scripts/run_evaluation.py [--fc-checkpoint results/checkpoints/best_model_fc.pt] \
    [--cnn-checkpoint results/checkpoints/best_model_cnn.pt] \
    [--channel TDL-A] [--mismatch-profile TDL-B] [--seed 42]
```

Evaluates LS (linear and DFT), MMSE (oracle and mismatched) and the NN estimators across the SNR range and saves all figures to `results/figures/`. A missing checkpoint just skips that NN.

### Tests

```bash
python -m pytest tests/ -v
```

---

## System Parameters

| Parameter | Value |
|---|---|
| FFT size | 64 subcarriers |
| Pilots | 8 (comb pattern) |
| Guard bands | 4 each side |
| Cyclic prefix | 16 samples |
| Modulation | QPSK |
| Channel model | TDL-A (3GPP TR 38.901) |
| Delay spread | 30 ns RMS |
| Doppler | 10 Hz |
| Sampling rate | 15.36 MHz |

---

## Output Figures

| File | Description |
|---|---|
| `nmse_vs_snr.png` | NMSE (dB) vs SNR for LS, MMSE, NN |
| `ber_vs_snr.png` | BER vs SNR with perfect CSI bound |
| `training_curves_<arch>.png` | Train/val MSE loss per epoch |
| `channel_realization.png` | |H(f)| estimation at SNR=10 dB |
| `mismatched_mmse.png` | Oracle vs mismatched-profile MMSE vs NN |
| `nmse_vs_snr_tdl_comparison.png` | NN NMSE across TDL-A/B/C |
| `nmse_vs_pilot_density.png` | NMSE vs number of pilots at SNR=10 dB |

---

## Architecture

```
Input: [Re(H_pilots), Im(H_pilots)]  →  (batch, 16)
FC(16→256) → LayerNorm → ReLU → Dropout(0.1)
FC(256→512) → LayerNorm → ReLU → Dropout(0.1)
FC(512→512) → LayerNorm → ReLU → Dropout(0.1)
FC(512→256) → LayerNorm → ReLU → Dropout(0.1)
FC(256→128) → (batch, 128) = [Re(H_full), Im(H_full)]
```

565,888 parameters. He initialization, Adam optimizer, ReduceLROnPlateau scheduler.

---

## Expected Results

| SNR (dB) | LS NMSE (dB) | MMSE NMSE (dB) | NN NMSE (dB) |
|---|---|---|---|
| -5 | -3 | -8 | -7 |
| 5 | -10 | -17 | -16 |
| 15 | -20 | -27 | -26 |
| 25 | -30 | -35 | -34 |

NN tracks MMSE closely without requiring explicit channel statistics.
