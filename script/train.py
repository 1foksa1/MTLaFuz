"""
================================================================================
MTLaFuz Framework: Enterprise-Grade Training & Orchestration Engine
File: train.py
Description: End-to-end training pipeline incorporating Feature-Level Fusion (FLF),
Model-Level Fusion (MLF), and Decision-Level Fusion (DLF) with Dempster-Shafer 
evidential reasoning, mixed-precision training, cosine annealing schedules, 
tensorboard logging, advanced checkpoint management, and automated reporting.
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
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp import GradScaler, autocast
from sklearn.metrics import classification_report, confusion_matrix

# Import MTLaFuz internal modules
from flf_attention import FeatureLevelFusionAttention
from mlf_ensemble import ModelLevelFusionEnsemble
from dlf_dempster import DecisionLevelFusionDempsterShafer
from metrics import compute_metrics

# Configure detailed logging format
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [%(name)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("mtlafuz_enterprise_training.log", mode="a")
    ]
)
logger = logging.getLogger("MTLaFuz-Orchestrator")


def set_deterministic_seed(seed_val: int = 42) -> None:
    """Enforces strict deterministic behavior across trials for absolute research reproducibility."""
    random.seed(seed_val)
    np.random.seed(seed_val)
    torch.manual_seed(seed_val)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_val)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    logger.info(f"Deterministic random seed locked to: {seed_val}")


class MTLaFuzFullModel(nn.Module):
    """
    Integrated MTLaFuz hierarchical architecture combining Feature-Level Fusion (FLF),
    Model-Level Fusion (MLF), and Decision-Level Fusion (DLF) with Dempster-Shafer conflict resolution.
    """
    def __init__(self, config: dict):
        super(MTLaFuzFullModel, self).__init__()
        flf_cfg = config['model']['feature_fusion']
        mlf_cfg = config['model']['model_fusion']
        dlf_cfg = config['model']['decision_fusion']
        
        # 1. Feature-Level Fusion Module (Multi-Head Attention)
        self.flf = FeatureLevelFusionAttention(
            net_dim=flf_cfg['net_dim'],
            log_dim=flf_cfg['log_dim'],
            uba_dim=flf_cfg['uba_dim'],
            hidden_dim=flf_cfg['hidden_dim'],
            num_heads=flf_cfg['num_heads']
        )
        
        # 2. Model-Level Fusion Module (Stacked Ensembling Classifier)
        self.mlf = ModelLevelFusionEnsemble(
            input_dim=flf_cfg['hidden_dim'],
            num_classes=mlf_cfg['num_classes'],
            dropout=mlf_cfg['dropout']
        )
        
        # 3. Decision-Level Fusion Module (Dempster-Shafer Evidential Reasoning)
        self.dlf = DecisionLevelFusionDempsterShafer(
            conflict_threshold=dlf_cfg['conflict_threshold']
        )
        
        logger.info("Successfully initialized MTLaFuz Full Hierarchical Architecture.")

    def forward(self, v_net: torch.Tensor, v_log: torch.Tensor, v_uba: torch.Tensor):
        # Pass modalities through attention alignment and feature fusion
        fused_features = self.flf(v_net, v_log, v_uba)
        
        # Pass through stacked classification layers
        logits = self.mlf(fused_features)
        
        # Apply Dempster-Shafer evidential conflict resolution
        adjusted_probs, preds = self.dlf(logits)
        
        return logits, preds, adjusted_probs


class SyntheticMultimodalDataset(Dataset):
    """
    Simulated multimodal temporal window dataset reflecting CIC-IDS2017 network traffic,
    system host logs, and User Behavior Analytics (UBA) telemetry distributions.
    """
    def __init__(self, num_samples: int = 30000, net_dim: int = 22, log_dim: int = 18, uba_dim: int = 10, attack_ratio: float = 0.06):
        super(SyntheticMultimodalDataset, self).__init__()
        logger.info(f"Generating synthetic multimodal dataset with {num_samples} samples (Attack Ratio: {attack_ratio*100}%)...")
        
        # Initialize standard normal tensors for each modality
        self.net_data = torch.randn(num_samples, net_dim)
        self.log_data = torch.randn(num_samples, log_dim)
        self.uba_data = torch.randn(num_samples, uba_dim)
        
        # Create class distribution matching real-world class imbalance
        self.labels = torch.zeros(num_samples, dtype=torch.long)
        num_attacks = int(attack_ratio * num_samples)
        self.attack_indices = np.random.choice(num_samples, size=num_attacks, replace=False)
        self.labels[self.attack_indices] = 1
        
        # Inject coordinated correlation signatures for multi-vector attack streams
        self.net_data[self.attack_indices] += 1.9
        self.log_data[self.attack_indices] += 1.5
        self.uba_data[self.attack_indices] += 1.3
        
        logger.info(f"Dataset generated. Benign samples: {num_samples - num_attacks} | Attack samples: {num_attacks}")

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return self.net_data[idx], self.log_data[idx], self.uba_data[idx], self.labels[idx]


def parse_arguments() -> argparse.Namespace:
    """Parses command-line arguments for custom training configurations."""
    parser = argparse.ArgumentParser(description="Enterprise Training Suite for MTLaFuz IDS Framework")
    parser.add_argument("--config", type=str, default="default_config.yaml", help="Path to YAML configuration file")
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs")
    parser.add_argument("--batch_size", type=int, default=None, help="Override batch size")
    parser.add_argument("--lr", type=float, default=None, help="Override initial learning rate")
    parser.add_argument("--use_amp", action="store_true", help="Enable Automatic Mixed Precision (AMP) training")
    parser.add_argument("--resume_checkpoint", type=str, default=None, help="Path to checkpoint to resume training from")
    parser.add_argument("--tensorboard_dir", type=str, default="runs/mtlafuz_experiment", help="Directory for TensorBoard logs")
    return parser.parse_args()


def train_single_epoch(model, dataloader, criterion, optimizer, scaler, device, use_amp, epoch):
    """Executes a single optimization epoch with optional mixed precision support."""
    model.train()
    running_loss = 0.0
    all_preds = []
    all_targets = []
    
    for batch_idx, (net, log, uba, targets) in enumerate(dataloader):
        net = net.to(device, non_blocking=True)
        log = log.to(device, non_blocking=True)
        uba = uba.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        
        optimizer.zero_grad()
        
        # Mixed precision execution context
        if use_amp:
            with autocast():
                logits, preds, _ = model(net, log, uba)
                loss = criterion(logits, targets)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits, preds, _ = model(net, log, uba)
            loss = criterion(logits, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
        running_loss += loss.item() * net.size(0)
        all_preds.extend(preds.detach().cpu().numpy())
        all_targets.extend(targets.detach().cpu().numpy())
        
    epoch_loss = running_loss / len(dataloader.dataset)
    metrics = compute_metrics(all_targets, all_preds)
    return epoch_loss, metrics


def validate_model(model, dataloader, criterion, device):
    """Evaluates model performance across validation or test partitions."""
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for net, log, uba, targets in dataloader:
            net = net.to(device, non_blocking=True)
            log = log.to(device, non_blocking=True)
            uba = uba.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            
            logits, preds, _ = model(net, log, uba)
            loss = criterion(logits, targets)
            
            running_loss += loss.item() * net.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
            
    eval_loss = running_loss / len(dataloader.dataset)
    metrics = compute_metrics(all_targets, all_preds)
    return eval_loss, metrics, all_targets, all_preds


def run_enterprise_training_pipeline():
    """Main orchestrator function managing the end-to-end research training workflow."""
    args = parse_arguments()
    
    if not os.path.exists(args.config):
        logger.critical(f"FATAL: Configuration file missing at target path: {args.config}")
        sys.exit(1)
        
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
        
    set_deterministic_seed(config['experiment']['seed'])
    device = torch.device(config['experiment']['device'] if torch.cuda.is_available() else 'cpu')
    logger.info(f"Assigned execution device: {device}")
    
    epochs = args.epochs if args.epochs else config['training']['epochs']
    batch_size = args.batch_size if args.batch_size else config['data']['batch_size']
    learning_rate = args.lr if args.lr else config['training']['learning_rate']
    use_amp = args.use_amp or (device.type == 'cuda')
    
    # Initialize TensorBoard Logging Suite
    writer = SummaryWriter(log_dir=args.tensorboard_dir)
    logger.info(f"TensorBoard logging stream initialized at: {args.tensorboard_dir}")
    
    # Instantiate Multimodal Dataset and Splits
    full_dataset = SyntheticMultimodalDataset(num_samples=35000)
    
    checkpoint_dir = config['training']['checkpoint_dir']
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    train_size = int(config['data']['train_split'] * len(full_dataset))
    val_size = int(config['data']['val_split'] * len(full_dataset))
    test_size = len(full_dataset) - train_size - val_size
    
    train_set, val_set, test_set = torch.utils.data.random_split(
        full_dataset, [train_size, val_size, test_size]
    )
    
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    
    # Build Model, Criterion, Optimizer, Scheduler, Scaler
    model = MTLaFuzFullModel(config).to(device)
    
    # Class-weighted cross entropy to account for real-world imbalance
    class_weights = torch.tensor([1.0, 16.5]).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=config['training']['weight_decay'])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=2, factor=0.5, verbose=True)
    scaler = GradScaler() if use_amp else None
    
    start_epoch = 1
    best_val_f1 = 0.0
    best_val_fpr = float('inf')
    
    # Resume checkpoint handling
    if args.resume_checkpoint and os.path.exists(args.resume_checkpoint):
        logger.info(f"Resuming pipeline state from checkpoint file: {args.resume_checkpoint}")
        checkpoint = torch.load(args.resume_checkpoint, map_location=device)
        model.load_state_dict(checkpoint['model_state'])
        optimizer.load_state_dict(checkpoint['optimizer_state'])
        start_epoch = checkpoint['epoch'] + 1
        best_val_f1 = checkpoint['best_val_f1']
        
    logger.info("Entering primary optimization and multi-level fusion training loop...")
    patience_counter = 0
    
    for epoch in range(start_epoch, epochs + 1):
        epoch_start_time = time.time()
        
        train_loss, train_metrics = train_single_epoch(
            model, train_loader, criterion, optimizer, scaler, device, use_amp, epoch
        )
        val_loss, val_metrics, _, _ = validate_model(model, val_loader, criterion, device)
        
        scheduler.step(val_loss)
        epoch_duration = time.time() - epoch_start_time
        
        # Log scalar metrics to TensorBoard
        writer.add_scalar("Loss/Train", train_loss, epoch)
        writer.add_scalar("Loss/Val", val_loss, epoch)
        writer.add_scalar("F1/Train", train_metrics['F1-Score'], epoch)
        writer.add_scalar("F1/Val", val_metrics['F1-Score'], epoch)
        writer.add_scalar("FPR/Val", val_metrics['FPR'], epoch)
        writer.add_scalar("Precision/Val", val_metrics['Precision'], epoch)
        writer.add_scalar("Recall/Val", val_metrics['Recall'], epoch)
        
        logger.info(
            f"Epoch [{epoch:03d}/{epochs:03d}] | Duration: {epoch_duration:.2f}s | "
            f"Train Loss: {train_loss:.4f} | Train F1: {train_metrics['F1-Score']:.2f}% | "
            f"Val Loss: {val_loss:.4f} | Val F1: {val_metrics['F1-Score']:.2f}% | Val FPR: {val_metrics['FPR']:.4f}%"
        )
        
        # Save checkpoint on validation F1-Score improvement
        if val_metrics['F1-Score'] > best_val_f1:
            best_val_f1 = val_metrics['F1-Score']
            best_val_fpr = val_metrics['FPR']
            patience_counter = 0
            best_ckpt_path = os.path.join(checkpoint_dir, "mtlafuz_best.pt")
            torch.save({
                'epoch': epoch,
                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'best_val_f1': best_val_f1,
                'best_val_fpr': best_val_fpr,
                'config': config
            }, best_ckpt_path)
            logger.info(f"--> Checkpoint updated & saved: Best Val F1 reached {best_val_f1:.2f}% (FPR: {best_val_fpr:.4f}%)")
        else:
            patience_counter += 1
            if patience_counter >= config['training']['patience']:
                logger.warning(f"Early stopping trigger activated at epoch {epoch} due to performance validation plateau.")
                break

    logger.info("Optimization loop concluded. Loading best checkpoint for final evaluation on held-out test set...")
    best_ckpt_path = os.path.join(checkpoint_dir, "mtlafuz_best.pt")
    if os.path.exists(best_ckpt_path):
        best_checkpoint = torch.load(best_ckpt_path, map_location=device)
        model.load_state_dict(best_checkpoint['model_state'])
        logger.info(f"Successfully loaded checkpoint from epoch {best_checkpoint['epoch']} with Val F1: {best_checkpoint['best_val_f1']:.2f}%")
        
    test_loss, test_metrics, test_targets, test_preds = validate_model(model, test_loader, criterion, device)
    
    logger.info("=" * 75)
    logger.info("FINAL EVALUATION METRICS REPORT (Held-Out Test Partition):")
    logger.info(f"Accuracy  : {test_metrics['Accuracy']:.2f}%")
    logger.info(f"Precision : {test_metrics['Precision']:.2f}%")
    logger.info(f"Recall    : {test_metrics['Recall']:.2f}%")
    logger.info(f"F1-Score  : {test_metrics['F1-Score']:.2f}%")
    logger.info(f"FPR       : {test_metrics['FPR']:.4f}%")
    logger.info(f"Confusion Matrix Breakdown -> TP: {test_metrics['TP']} | TN: {test_metrics['TN']} | FP: {test_metrics['FP']} | FN: {test_metrics['FN']}")
    logger.info("=" * 75)
    
    # Print detailed classification report to console logs
    report = classification_report(test_targets, test_preds, digits=4)
    logger.info("Detailed Scikit-Learn Classification Report:\n" + report)
    
    # Export formal summary results file
    summary_path = os.path.join(checkpoint_dir, "evaluation_summary_report.json")
    with open(summary_path, 'w') as sf:
        json.dump(test_metrics, sf, indent=4)
    logger.info(f"Formal evaluation JSON summary successfully exported to: {summary_path}")
    
    writer.close()
    logger.info("MTLaFuz pipeline execution successfully terminated.")


if __name__ == "__main__":
    run_enterprise_training_pipeline()
