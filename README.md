---To be uploaded soon
# MTLaFuz: 

Official implementation of the **MTLaFuz** framework, as presented in the manuscript *..."*.

## Overview
**MTLaFuz** is a hierarchical, multi-modal intrusion detection architecture designed to correlate heterogeneous security telemetry across 60-second temporal windows:
1. **Feature-Level Fusion (FLF):** Harmonizes and aligns Network Traffic ($V_{NET}$), System Logs ($V_{LOG}$), and User Behavior Analytics ($V_{UBA}$) via multi-head attention.
2. **Model-Level Fusion (MLF):** Combines diverse base learners (XGBoost, CNN, GRU) through stacked ensemble learning.
3. **Decision-Level Fusion (DLF):** Applies Dempster-Shafer evidential reasoning to resolve conflicting modality evidence and suppress false positives.

---

## Repository Structure

```text
MTLaFuz/
├── configs/
│   └── default_config.yaml      # Model hyperparameters and window settings
├── data/
│   ├── preprocess_cicids.py     # Preprocessing pipeline for CIC-IDS2017 flow features
│   └── simulate_uba_logs.py     # Script to structure UBA and system log streams
├── src/
│   ├── models/
│   │   ├── flf_attention.py     # Feature-Level Fusion & Multi-Head Attention module
│   │   ├── mlf_ensemble.py      # Model-Level Fusion stacking architecture
│   │   └── dlf_dempster.py      # Decision-Level Fusion (Dempster-Shafer reasoning)
│   └── utils/
│       └── metrics.py           # Confusion matrix, F1-Score, FPR, and CI calculations
├── scripts/
│   ├── train.py                 # Main training entry point
│   ├── evaluate.py              # Reproduces Table 3 comparative metrics
│   └── run_ablation.py          # Runs 50-trial ablation and modality dropout tests
├── requirements.txt
└── README.md
