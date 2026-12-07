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

Installation & Setup:
Prerequisites
Python 3.9+
PyTorch 2.0+ (CUDA recommended; benchmarked on NVIDIA RTX 4090)

Environment Setup:
Bash
git clone [https://github.com/](https://github.com/1foksa1/MTLaFuz.git)
cd MTLaFuz
pip install -r requirements.txt

Dataset Preparation:
1. Dataset PreparationNetwork Traffic ($V_{NET}$): Download the public CIC-IDS2017 dataset and place the CSV files inside data/raw/cicids2017/.
2. Preprocessing & Alignment: Run the preprocessing script to extract the 22 traffic features and align them into 60-second non-overlapping windows alongside the 18 log features and 10 UBA features:
python data/preprocess_cicids.py --input data/raw/ --output data/processed/

Reproducing Results:
1. Train the Full MTLaFuz ArchitectureBashpython scripts/train.py --config configs/default_config.yaml --trials 50
2. Evaluate and Generate Metrics (Table 3)To evaluate the trained model on the held-out test set ($N_{test} = 370,000$) and compute 95% confidence intervals across 50 independent trials:Bashpython scripts/evaluate.py --checkpoint checkpoints/mtlafuz_full.pt
3. Run Ablation & Modality Dropout StudiesTo reproduce the single-modality baselines, two-layer variants (FLF+MLF w/o DLF), and modality dropout robustness benchmarks:Bashpython scripts/run_ablation.py --trials 50
Benchmark 

