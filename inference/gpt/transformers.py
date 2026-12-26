''' blocks/transformers.py

Suposedly here's where we define the transformer'''

# Dependencies
import torch
from torch import nn

# Structures
class Attention(nn.Module):
    def __init__(self, hidden_size, num_heads, max_positions):
        super().__init__()
        self.num_heads = num_heads
        self.hidden_size = hidden_size 
        self.head_dim = hidden_size // num_heads

        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

        self.register_buffer("tril", torch.tril(torch.ones(1,1, max_positions, max_positions)))

    def forward(self, x):
        B, T, C = x.size()
        query = self.q_proj(x)
        key = self.k_proj(x)
        value = self.v_proj(x)

        attn_weights = query @ key.transpose(-1, -2)
        attn_weights = attn_weights / (self.head_dim ** 0.5)
        attn_weights = attn_weights.masked_fill(self.tril[:,:,:T,:T] == 0, float('-inf'))
        attn_weights = torch.softmax(attn_weights, dim=-1).to(value.dtype)

        output = attn_weights @ value 
        output = output.transpose(1,2).contiguous().view(B, T, self.hidden_size)
        output = self.o_proj(output)
        return output

class Transformer():
    ''' Consisting of an Attention Layer, FFN and
    Normalization layers'''

    ...


# Defs
