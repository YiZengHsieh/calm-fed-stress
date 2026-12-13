# CALM-Fed — Cross-Modal Contrastive Federated Learning for On-Device Stress Detection

Reference implementation for the draft paper *"CALM-Fed: Cross-Modal Contrastive Federated Learning
of Lightweight Multimodal Encoders for Privacy-Preserving On-Device Stress Detection"*
(IEEE Sensors Journal style manuscript, draft of 2026-12-13).

> 中文摘要：本 repo 實作 CALM-Fed（四種生理模態的 1-D CNN 編碼器、遮罩式注意力閘控融合、跨模態與模態內
> InfoNCE 自監督預訓練、FedProx 聯邦學習兩階段訓練、BN 折疊與 int8 量化、MCU 能耗估算模型），
> 以及 Stress-Predict 上的完整實驗流程。下方列出本次實際跑出的數字，以及和草稿不一致的地方。

## Method

* **Encoders** (Table I): cardiac pulse (PPG/BVP or ECG, 64 Hz, 30 s = 1920 samples) uses four strided
  Conv1d-BN-ReLU blocks; EDA, respiration (or PPG-derived respiration, PDR) and skin temperature
  (4 Hz, 120 samples) use three. Each ends in global average pooling to d = 32.
  13,170 inference parameters, 424,576 MACs per window (checked in `tests/`).
* **Fusion** (Eqs. 1-3): masked attention gate `α_m ∝ a_m exp(v^T tanh(W_g h_m))` over the available
  modalities, then a 32-16-2 MLP. Concatenation and mean fusion are implemented for the ablation.
* **Phase I** (Eqs. 4-7): cross-modal + λ·intra-modal InfoNCE (τ = 0.2, λ = 0.5), normalised by the
  number of available pairs and modalities, so clients with missing sensors can join.
* **Federated optimisation** (Eqs. 8-10): FedProx (µ = 0.01; µ = 0 gives FedAvg), q = 0.5 of clients
  per round, one local epoch of Adam, size-weighted averaging including BN statistics.
* **Phase II**: class-weighted cross-entropy (1, 2), modality dropout 0.2, model selected by
  validation-client AUROC. Full fine-tuning or frozen encoders (gate + head only).
* **Deployment**: BN folding, per-channel symmetric weight quantisation and per-tensor asymmetric
  activation quantisation calibrated on 200 windows (simulated in floating point), plus the
  analytical MCU energy/latency model of Eqs. (16)-(17).

## Layout

| Path | Content |
|---|---|
| `calmfed/models.py` | Encoders, gated fusion, classifier, MAC counter |
| `calmfed/ssl.py` | Augmentations and masked cross/intra-modal InfoNCE |
| `calmfed/fed.py` | FedAvg/FedProx simulation for both phases, metrics |
| `calmfed/data.py` | Stress-Predict windowing and labels, PDR, WESAD S7, NeuroKit2 clients, Dirichlet skew |
| `calmfed/features.py` | 13 handcrafted features and 11 classical classifiers |
| `calmfed/quant.py` | BN folding, b-bit PTQ, SQNR of the fused embedding |
| `calmfed/energy.py` | MCU energy/latency model (estimates only) |
| `experiments/run_all.py` | Every table in `results/` |
| `scripts/download_data.py` | Downloads the public data into `data/` |
| `tests/test_smoke.py` | Random-data smoke tests (about 20 s) |

## Data (not stored in this repository)

| Name | Source | Role |
|---|---|---|
| Stress-Predict (Iqbal et al.) | `italha-d/Stress-Predict-Dataset` on GitHub (MIT licence): per-second labels and Empatica E4 BVP/EDA/TEMP | 34 labelled clients (S01 has no labels) |
| WESAD S7, RespiBAN chest excerpt | `ubco-db/sampledata` on GitHub (500,000 samples, 714 s) | one unlabelled SSL client with all four modalities. WESAD is for non-commercial academic use. |
| NeuroKit2 example recordings | downloaded by `neurokit2` | unlabelled SSL clients and a proxy task |

Windows are 30 s with a 10 s hop; windows with less than 80 % label purity are dropped, which gives
10,784 windows (32.6 % stress). Test subjects: S04, S12, S13, S18, S19, S22, S27, S28, S33, S35
(3,199 windows); 4 validation subjects are drawn with seed 0 from the remaining 24.

## Install and run

```bash
pip install -r requirements.txt
python scripts/download_data.py                  # about 230 MB
python -m pytest -q tests
python experiments/run_all.py --rounds 30 --seeds 3   # about 1 h on a 4-core CPU
```

## Where the paper's tables come from

| Paper | File |
|---|---|
| Table III, 21 of the 23 methods | `results/table3_comparison.csv` |
| Table IV, Phase-II seeds | `results/table4_seeds.csv` |
| Fig. 4, AUROC vs round | `results/fig4_auroc_vs_round.csv` |
| Linear probes | `results/table_linear_probe.csv` |
| Test-time modality ablation | `results/table_modality_ablation.csv` |
| Quantisation (bits, SQNR, size) | `results/table_quantisation.csv` |
| Non-IID severity (Dirichlet α) | `results/table_noniid.csv` |
| Label efficiency | `results/table_label_efficiency.csv` |
| NeuroKit2 proxy task | `results/table_neurokit_proxy.csv` |
| Complexity and energy | `results/table_complexity_energy_ESTIMATES.csv` |

## Results of the run in this repository (CPU, 2026-12-13, 30 + 30 rounds)

Pooled over the 3,199 test windows:

| Method | BAcc | macro-F1 | AUROC |
|---|---|---|---|
| HC + logistic regression (central) | 0.741 | 0.724 | **0.814** |
| 1-D CNN, gated fusion (central) | 0.733 | 0.728 | 0.787 |
| FedAvg from scratch | 0.500 | 0.400 | 0.607 |
| FedAvg + SimCLR-FL | 0.705 | 0.706 | 0.780 |
| FedProx + cross-modal only | 0.683 | 0.686 | 0.776 |
| CALM-Fed, concat fusion | 0.703 | 0.704 | 0.774 |
| CALM-Fed, frozen encoder | 0.686 | 0.651 | 0.746 |
| CALM-Fed (full FT) | 0.504 | 0.412 | 0.702 |

Over 3 Phase-II seeds: FedAvg 0.689 ± 0.062 AUROC, FedAvg + SimCLR-FL 0.746 ± 0.027,
CALM-Fed 0.736 ± 0.026. Linear probe on frozen encoders: random 0.789, CALM-Fed SSL 0.803.
EDA alone gives the best single-modality AUROC (0.776) and skin temperature does not help.
int8 weights and activations leave AUROC unchanged (0.702 → 0.702, SQNR of the fused embedding 23 dB).

### What this run does and does not support

* **Self-supervised initialisation helps and stabilises federated training** (all SSL-initialised
  variants beat FedAvg/FedProx from scratch, and their seed spread is smaller).
* **The draft's headline claim is not reproduced.** In this run CALM-Fed with full fine-tuning is
  *not* the best federated method: its selected checkpoint ranks windows reasonably (AUROC 0.70) but
  predicts "no stress" for almost every window at the 0.5 threshold (BAcc ≈ 0.50). SimCLR-FL,
  cross-modal-only pretraining and concatenation fusion do better. The numbers in the draft PDF
  (CALM-Fed 0.784 AUROC, best F1) should be replaced by these, or the Phase-II recipe revisited
  (e.g., threshold or calibration on validation clients, lower learning rate), before submission.
* The centralised handcrafted-feature logistic regression remains the strongest model, as the draft says.
* Non-IID and label-efficiency sweeps also show threshold collapse at 0.5 for most runs; read their
  AUROC columns only.

## Honest notes and limitations

* Single split, ten test subjects; differences below about 0.02 AUROC are within noise.
* Two rows of the draft's Table III (two-speed fine-tuning) are not implemented here.
* All federated training is simulated on one machine; no real devices or communication.
* Quantisation is simulated (fake-quant in floating point), not run with an integer kernel.
* **Energy and latency numbers are analytical estimates** with assumed constants
  (e_MAC 2–10 pJ, κ = 0.5, f_clk = 64 MHz), not measurements.
* The NeuroKit2 proxy task is confounded by recording identity and is only a pipeline sanity check.
* Table V of the draft (literature results on other datasets) is quoted, not computed.

## Citation

Draft manuscript, not yet submitted. Please do not cite these numbers as published results.
