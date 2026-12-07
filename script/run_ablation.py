"""
================================================================================
MTLaFuz Framework: Ablation Study & Modality Dropout Orchestrator
File: run_ablation.py
Description: Executes systematic ablation and modality dropout trials (e.g., 50 independent 
runs) comparing the full MTLaFuz architecture against variants such as FLF+MLF w/o DLF 
and single-modality baselines to reproduce rigorous statistical performance metrics.
================================================================================
"""

import os
import sys
import yaml
import time
import json
import argparse
import logging
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# Import MTLaFuz internal modules
from flf_attention import FeatureLevelFusionAttention
from mlf_ensemble import ModelLevelFusionEnsemble
from dlf_dempster import DecisionLevelFusionDempsterShafer
from metrics import compute_metrics

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [%(name)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("mtlafuz_ablation.log", mode="a")
    ]
)
logger = logging.getLogger("MTLaFuz-Ablation")


def set_deterministic_seed(seed_val: int) -> None:
    """Enforces strict deterministic seed locking for trial reproducibility."""
    random.seed(seed_val)
    np.random.seed(seed_val)
    torch.manual_seed(seed_val)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_val)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class AblationMTLaFuzModel(nn.Module):
    """
    Configurable MTLaFuz variant model allowing selective ablation of 
    Feature-Level Fusion (FLF), Model-Level Fusion (MLF), and Decision-Level Fusion (DLF).
    """
    def __init__(self, config: dict, enable_dlf: bool = True, active_modalities: list = ['net', 'log', 'uba']):
        super(AblationMTLaFuzModel, self).__init__()
        flf_cfg = config['model']['feature_fusion']
        mlf_cfg = config['model']['model_fusion']
        dlf_cfg = config['model']['decision_fusion']
        
        self.enable_dlf = enable_dlf
        self.active_modalities = active_modalities
        
        # Feature-Level Fusion
        self.flf = FeatureLevelFusionAttention(
            net_dim=flf_cfg['net_dim'],
            log_dim=flf_cfg['log_dim'],
            uba_dim=flf_cfg['uba_dim'],
            hidden_dim=flf_cfg['hidden_dim'],
            num_heads=flf_cfg['num_heads']
        )
        
        # Model-Level Fusion Classifier
        self.mlf = ModelLevelFusionEnsemble(
            input_dim=flf_cfg['hidden_dim'],
            num_classes=mlf_cfg['num_classes'],
            dropout=mlf_cfg['dropout']
        )
        
        # Decision-Level Fusion (Dempster-Shafer)
        self.dlf = DecisionLevelFusionDempsterShafer(
            conflict_threshold=dlf_cfg['conflict_threshold']
        )

    def forward(self, v_net: torch.Tensor, v_log: torch.Tensor, v_uba: torch.Tensor):
        # Modality dropout simulation for ablation testing
        if 'net' not in self.active_modalities:
            v_net = torch.zeros_like(v_net)
        if 'log' not in self.active_modalities:
            v_log = torch.zeros_like(v_log)
        if 'uba' not in self.active_modalities:
            v_uba = torch.zeros_like(v_uba)
            
        fused_features = self.flf(v_net, v_log, v_uba)
        logits = self.mlf(fused_features)
        
        if self.enable_dlf:
            adjusted_probs, preds = self.dlf(logits)
        else:
            probs = torch.softmax(logits, dim=-1)
            _, preds = torch.max(probs, dim=-1)
            adjusted_probs = probs
            
        return logits, preds, adjusted_probs


class SyntheticMultimodalDataset(Dataset):
    """Simulated multimodal dataset for ablation and trial benchmarking."""
    def __init__(self, num_samples: int = 15000, net_dim: int = 22, log_dim: int = 18, uba_dim: int = 10, attack_ratio: float = 0.06):
        super(SyntheticMultimodalDataset, self).__init__()
        self.net_data = torch.randn(num_samples, net_dim)
        self.log_data = torch.randn(num_samples, log_dim)
        self.uba_data = torch.randn(num_samples, uba_dim)
        
        self.labels = torch.zeros(num_samples, dtype=torch.long)
        num_attacks = int(attack_ratio * num_samples)
        attack_indices = np.random.choice(num_samples, size=num_attacks, replace=False)
        self.labels[attack_indices] = 1
        
        self.net_data[attack_indices] += 1.8
        self.log_data[attack_indices] += 1.5
        self.uba_data[attack_indices] += 1.3

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return self.net_data[idx], self.log_data[idx], self.uba_data[idx], self.labels[idx]


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ablation Study Suite for MTLaFuz Framework")
    parser.add_argument("--config", type=str, default="default_config.yaml", help="Path to YAML config file")
    parser.add_argument("--trials", type=int, default=10, help="Number of independent trials per variant (e.g., 50)")
    parser.add_argument("--epochs_per_trial", type=int, default=10, help="Epochs per trial for rapid ablation execution")
    return parser.parse_args()


def run_single_trial(config, variant_name, enable_dlf, active_modalities, dataset, device, epochs):
    """Executes a single training and evaluation trial for a specific architectural variant."""
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_set, test_set = torch.utils.data.random_split(dataset, [train_size, test_size])
    
    train_loader = DataLoader(train_set, batch_size=config['data']['batch_size'], shuffle=True)
    test_loader = DataLoader(test_set, batch_size=config['data']['batch_size'], shuffle=False)
    
    model = AblationMTLaFuzModel(config, enable_dlf=enable_dlf, active_modalities=active_modalities).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=config['training']['learning_rate'], weight_decay=config['training']['weight_decay'])
    
    # Quick Training Loop
    for epoch in range(epochs):
        model.train()
        for net, log, uba, targets in train_loader:
            net, log, uba, targets = net.to(device), log.to(device), uba.to(device), targets.to(device)
            optimizer.zero_grad()
            logits, _, _ = model(net, log, uba)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            
    # Evaluation Phase
    model.eval()
    all_preds = []
    all_targets = []
    with torch.no_grad():
        for net, log, uba, targets in test_loader:
            net, log, uba, targets = net.to(device), log.to(device), uba.to(device), targets.to(device)
            _, preds, _ = model(net, log, uba)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.numpy())
            
    metrics = compute_metrics(all_targets, all_preds)
    return metrics


def execute_ablation_suite():
    args = parse_arguments()
    
    if not os.path.exists(args.config):
        logger.critical(f"Configuration file missing: {args.config}")
        sys.exit(1)
        
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
        
    device = torch.device(config['experiment']['device'] if torch.cuda.is_available() else 'cpu')
    logger.info(f"Starting MTLaFuz Ablation Suite across {args.trials} trials per variant on {device}...")
    
    dataset = SyntheticMultimodalDataset(num_samples=12000)
    
    variants = {
        "MTLaFuz (Full Architecture)": {"dlf": True, "modalities": ['net', 'log', 'uba']},
        "MTLaFuz (FLF+MLF w/o DLF)": {"dlf": False, "modalities": ['net', 'log', 'uba']},
        "Traffic Only Baseline (T-Base)": {"dlf": True, "modalities": ['net']},
        "Network + Logs Only": {"dlf": True, "modalities": ['net', 'log']}
    }
    
    aggregate_results = {}
    
    for variant_name, settings in variants.items():
        logger.info(f"Evaluating architectural variant: {variant_name}...")
        trial_f1s = []
        trial_fprs = []
        
        for trial in range(1, args.trials + 1):
            seed_val = 42 + trial
            set_deterministic_seed(seed_val)
            
            metrics = run_single_trial(
                config=config,
                variant_name=variant_name,
                enable_dlf=settings['dlf'],
                active_modalities=settings['modalities'],
                dataset=dataset,
                device=device,
                epochs=args.epochs_per_trial
            )
            
            trial_f1s.append(metrics['F1-Score'])
            trial_fprs.append(metrics['FPR'])
            
        mean_f1 = np.mean(trial_f1s)
        std_f1 = np.std(trial_f1s)
        mean_fpr = np.mean(trial_fprs)
        std_fpr = np.std(trial_fprs)
        
        aggregate_results[variant_name] = {
            "Mean_F1": float(mean_f1),
            "Std_F1": float(std_f1),
            "Mean_FPR": float(mean_fpr),
            "Std_FPR": float(std_fpr)
        }
        logger.info(f"--> {variant_name} | Mean F1: {mean_f1:.2f}% (±{std_f1:.2f}) | Mean FPR: {mean_fpr:.4f}% (±{std_fpr:.4f})")
        
    # Save ablation summary report
    output_path = "checkpoints/ablation_summary_report.json"
    os.makedirs("checkpoints", exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(aggregate_results, f, indent=4)
    logger.info(f"Ablation summary report successfully exported to {output_path}")


if __name__ == "__main__":
    execute_ablation_suite()
