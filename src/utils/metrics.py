import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, accuracy_score

def compute_metrics(y_true, y_pred, y_prob=None):
    """
    Computes standard cybersecurity evaluation metrics:
    Accuracy, Precision, Recall (TPR), F1-Score, and False Positive Rate (FPR).
    """
    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary', zero_division=0)
    
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
    else:
        tn, fp, fn, tp = 0, 0, 0, 0
        
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    
    return {
        "Accuracy": acc * 100.0,
        "Precision": precision * 100.0,
        "Recall": recall * 100.0,
        "F1-Score": f1 * 100.0,
        "FPR": fpr * 100.0,
        "TP": int(tp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn)
    }
