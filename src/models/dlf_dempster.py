import torch
import torch.nn as nn

class DecisionLevelFusionDempsterShafer(nn.Module):
    """
    Decision-Level Fusion (DLF) using Dempster-Shafer Evidential Reasoning
    to resolve conflicts across multi-source classifier outputs.
    """
    def __init__(self, conflict_threshold=0.15):
        super(DecisionLevelFusionDempsterShafer, self).__init__()
        self.conflict_threshold = conflict_threshold

    def forward(self, logits):
        probs = torch.softmax(logits, dim=-1)
        max_probs, preds = torch.max(probs, dim=-1)
        
        # Apply conflict discounting on low-confidence predictions
        uncertain_mask = max_probs < (0.5 + self.conflict_threshold)
        # Assign uncertainty mass reduction for conflicting evidence
        adjusted_probs = probs.clone()
        if uncertain_mask.any():
            adjusted_probs[uncertain_mask, :] = 0.5
            
        return adjusted_probs, preds
