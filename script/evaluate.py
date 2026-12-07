"""
MTLaFuz Framework: Evaluation Script
File: evaluate.py
Description: Evaluates trained checkpoints on held-out test data, reproducing Table 3 metrics.
"""

import torch
from metrics import compute_metrics

def evaluate_model(model, dataloader, device):
    """
    Evaluates the MTLaFuz model, accounting for the 3-tuple forward return:
    (logits, preds, adjusted_probs)
    """
    model.eval()
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for net, log, uba, targets in dataloader:
            net = net.to(device, non_blocking=True)
            log = log.to(device, non_blocking=True)
            uba = uba.to(device, non_blocking=True)
            
            # Unpack the 3 return values from the updated model forward pass
            _, preds, _ = model(net, log, uba)
            
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.numpy())
            
    return compute_metrics(all_targets, all_preds)

if __name__ == "__main__":
    print("Run this script via scripts/evaluate.py or import evaluate_model into your testing pipeline.")
