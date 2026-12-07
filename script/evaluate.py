import torch
from metrics import compute_metrics

def evaluate_model(model, dataloader, device):
    model.eval()
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for net, log, uba, targets in dataloader:
            net, log, uba = net.to(device), log.to(device), uba.to(device)
            outputs = model(net, log, uba)
            _, preds = torch.max(outputs, dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.numpy())
            
    return compute_metrics(all_targets, all_preds)
