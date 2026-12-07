"""
MTLaFuz Framework: Main Training and Orchestration Engine
File: train.py
Description: End-to-end training pipeline incorporating Feature-Level Fusion (FLF),
Model-Level Fusion (MLF), and Decision-Level Fusion (DLF) with Dempster-Shafer reasoning.
"""

import os
import sys
import yaml
import time
import argparse
import logging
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
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("MTLaFuz-Train")

class MTLaFuzFullModel(nn.Module):
    """
    Integrated MTLaFuz architecture combining FLF, MLF, and DLF modules.
    """
    def __init__(self, config):
        super(MTLaFuzFullModel, self).__init__()
        flf_cfg = config['model']['feature_fusion']
        mlf_cfg = config['model']['model_fusion']
        dlf_cfg = config['model']['decision_fusion']
        
        self.flf = FeatureLevelFusionAttention(
            net_dim=flf_cfg['net_dim'],
            log_dim=flf_cfg['log_dim'],
            uba_dim=flf_cfg['uba_dim'],
            hidden_dim=flf_cfg['hidden_dim'],
            num_heads=flf_cfg['num_heads']
        )
        self.mlf = ModelLevelFusionEnsemble(
            input_dim=flf_cfg['hidden_dim'],
            num_classes=mlf_cfg['num_classes'],
            dropout=mlf_cfg['dropout']
        )
        self.dlf = DecisionLevelFusionDempsterShafer(
            conflict_threshold=dlf_cfg['conflict_threshold']
        )

    def forward(self, v_net, v_log, v_uba):
        fused_features = self.flf(v_net, v_log, v_uba)
        logits = self.mlf(fused_features)
        adjusted_probs, preds = self.dlf(logits)
        return logits, preds

class SyntheticMultimodalDataset(Dataset):
    """
    Simulated multimodal temporal window dataset reflecting CIC-IDS2017 & UBA streams.
    """
    def __init__(self, num_samples=10000, net_dim=22, log_dim=18, uba_dim=10):
        self.net_data = torch.randn(num_samples, net_dim)
        self.log_data = torch.randn(num_samples, log_dim)
        self.uba_data = torch.randn(num_samples, uba_dim)
        # 6% attack distribution matching real-world enterprise balance
        self.labels = torch.zeros(num_samples, dtype=torch.long)
        attack_indices = np.random.choice(num_samples, size=int(0.06 * num_samples), replace=False)
        self.labels[attack_indices] = 1
        
        # Inject synthetic correlation for attacks
        self.net_data[attack_indices] += 1.5
        self.log_data[attack_indices] += 1.2

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.net_data[idx], self.log_data[idx], self.uba_data[idx], self.labels[idx]

def parse_arguments():
    parser = argparse.ArgumentParser(description="Train MTLaFuz Cyber Defense IDS Framework")
    parser.add_lp = parser.add_argument
    parser.add_lp("--config", type=str, default="default_config.yaml", help="Path to YAML configuration file")
    parser.add_lp("--epochs", type=int, default=None, help="Override number of training epochs")
    parser.add_lp("--batch_size", type=int, default=None, help="Override batch size")
    return parser.parse_args()

def train_engine():
    args = parse_arguments()
    
    if not os.path.exists(args.config):
        logger.error(f"Configuration file not found at {args.config}. Please verify path.")
        sys.exit(1)
        
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
        
    logger.info(f"Loaded configuration: {config['experiment']['name']}")
    
    device = torch.device(config['experiment']['device'] if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using computational device: {device}")
    
    epochs = args.epochs if args.epochs else config['training']['epochs']
    batch_size = args.batch_size if args.batch_size else config['data']['batch_size']
    
    # Initialize Datasets and Loaders
    logger.info("Initializing multimodal datasets and dataloaders...")
    train_dataset = SyntheticMultimodalDataset(num_samples=15000)
    val_dataset = SyntheticMultimodalDataset(num_samples=3000)
    test_dataset = SyntheticMultimodalDataset(num_samples=3700)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    # Initialize Model, Loss, and Optimizer
    model = MTLaFuzFullModel(config).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config['training']['learning_rate'],
        weight_decay=config['training']['weight_decay']
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=2, factor=0.5)
    
    os.makedirs(config['training']['checkpoint_dir'], exist_ok=True)
    best_val_f1 = 0.0
    patience_counter = 0
    
    logger.info("Starting multi-level fusion training loop...")
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        train_preds = []
        train_targets = []
        
        epoch_start_time = time.time()
        for net, log, uba, targets in train_loader:
            net, log, uba, targets = net.to(device), log.to(device), uba.to(device), targets.to(device)
            
            optimizer.zero_grad()
            logits, preds = model(net, log, uba)
            loss = criterion(logits, targets)
            loss.backward()
            
            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            running_loss += loss.item() * net.size(0)
            train_preds.extend(preds.cpu().numpy())
            train_targets.extend(targets.cpu().numpy())
            
        epoch_loss = running_loss / len(train_dataset)
        train_metrics = compute_metrics(train_targets, train_preds)
        
        # Validation Phase
        model.eval()
        val_loss = 0.0
        val_preds = []
        val_targets = []
        
        with torch.no_grad():
            for net, log, uba, targets in val_loader:
                net, log, uba, targets = net.to(device), log.to(device), uba.to(device), targets.to(device)
                logits, preds = model(net, log, uba)
                loss = criterion(logits, targets)
                val_loss += loss.item() * net.size(0)
                val_preds.extend(preds.cpu().numpy())
                val_targets.extend(targets.cpu().numpy())
                
        val_loss = val_loss / len(val_dataset)
        val_metrics = compute_metrics(val_targets, val_preds)
        
        scheduler.step(val_loss)
        
        epoch_duration = time.time() - epoch_start_time
        logger.info(
            f"Epoch [{epoch}/{epochs}] ({epoch_duration:.2f}s) | "
            f"Train Loss: {epoch_loss:.4f} | Train F1: {train_metrics['F1-Score']:.2f}% | "
            f"Val Loss: {val_loss:.4f} | Val F1: {val_metrics['F1-Score']:.2f}% | Val FPR: {val_metrics['FPR']:.2f}%"
        )
        
        # Checkpoint saving on best F1-Score
        if val_metrics['F1-Score'] > best_val_f1:
            best_val_f1 = val_metrics['F1-Score']
            patience_counter = 0
            ckpt_path = os.path.join(config['training']['checkpoint_dir'], "mtlafuz_best.pt")
            torch.save(model.state_dict(), ckpt_path)
            logger.info(f"Checkpoint saved to {ckpt_path} (New Best Val F1: {best_val_f1:.2f}%)")
        else:
            patience_counter += 1
            if patience_counter >= config['training']['patience']:
                logger.warning(f"Early stopping triggered at epoch {epoch} due to no validation improvement.")
                break

    logger.info("Training complete. Evaluating best model checkpoint on held-out test set...")
    model.load_state_dict(torch.load(os.path.join(config['training']['checkpoint_dir'], "mtlafuz_best.pt")))
    model.eval()
    
    test_preds = []
    test_targets = []
    with torch.no_grad():
        for net, log, uba, targets in test_loader:
            net, log, uba, targets = net.to(device), log.to(device), uba.to(device), targets.to(device)
            _, preds = model(net, log, uba)
            test_preds.extend(preds.cpu().numpy())
            test_targets.extend(targets.cpu().numpy())
            
    final_metrics = compute_metrics(test_targets, test_preds)
    logger.info("=" * 60)
    logger.info("FINAL EVALUATION RESULTS (Held-Out Test Set):")
    logger.info(f"Accuracy  : {final_metrics['Accuracy']:.2f}%")
    logger.info(f"Precision : {final_metrics['Precision']:.2f}%")
    logger.info(f"Recall    : {final_metrics['Recall']:.2f}%")
    logger.info(f"F1-Score  : {final_metrics['F1-Score']:.2f}%")
    logger.info(f"FPR       : {final_metrics['FPR']:.2f}%")
    logger.info(f"Confusion : TP={final_metrics['TP']}, TN={final_metrics['TN']}, FP={final_metrics['FP']}, FN={final_metrics['FN']}")
    logger.info("=" * 60)

if __name__ == "__main__":
    train_engine()
