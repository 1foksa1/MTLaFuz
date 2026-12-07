import torch
import torch.nn as nn

class FeatureLevelFusionAttention(nn.Module):
    """
    Feature-Level Fusion (FLF) using Multi-Head Attention to align
    heterogeneous modalities: Network Traffic, System Logs, and UBA streams.
    """
    def __init__(self, net_dim=22, log_dim=18, uba_dim=10, hidden_dim=64, num_heads=4):
        super(FeatureLevelFusionAttention, self).__init__()
        self.net_proj = nn.Linear(net_dim, hidden_dim)
        self.log_proj = nn.Linear(log_dim, hidden_dim)
        self.uba_proj = nn.Linear(uba_dim, hidden_dim)
        
        self.attention = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=num_heads, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)
        self.fc_out = nn.Linear(hidden_dim * 3, hidden_dim)

    def forward(self, v_net, v_log, v_uba):
        h_net = self.net_proj(v_net).unsqueeze(1)
        h_log = self.log_proj(v_log).unsqueeze(1)
        h_uba = self.uba_proj(v_uba).unsqueeze(1)
        
        fused_seq = torch.cat([h_net, h_log, h_uba], dim=1)
        attn_out, _ = self.attention(fused_seq, fused_seq, fused_seq)
        attn_out = self.norm(attn_out + fused_seq)
        
        b, s, d = attn_out.shape
        flattened = attn_out.reshape(b, s * d)
        return self.fc_out(flattened)
