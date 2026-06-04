from collections import OrderedDict
from typing import Tuple, Union, Iterable

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class LayerNorm(nn.LayerNorm):
    """Subclass torch's LayerNorm to handle fp16."""

    def forward(self, x: torch.Tensor):
        orig_type = x.dtype
        ret = super().forward(x.type(torch.float32))
        return ret.type(orig_type)


class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor):
        return x * torch.sigmoid(1.702 * x)


class ResidualAttentionBlock(nn.Module):
    def __init__(self, d_model: int, n_head: int, attn_mask: torch.Tensor = None):
        super().__init__()

        self.attn = nn.MultiheadAttention(d_model, n_head)
        self.ln_1 = LayerNorm(d_model)
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(d_model, d_model * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(d_model * 4, d_model))
        ]))
        self.ln_2 = LayerNorm(d_model)
        self.attn_mask = attn_mask

    def attention(self, x: torch.Tensor,key_padding_mask: torch.Tensor):
        self.attn_mask = self.attn_mask.to(dtype=x.dtype, device=x.device) if self.attn_mask is not None else None
       
        return self.attn(x, x, x, need_weights=False, attn_mask=self.attn_mask,key_padding_mask=key_padding_mask)[0]

    def forward(self, x: torch.Tensor,key_padding_mask: torch.Tensor):
        x = x + self.attention(self.ln_1(x),key_padding_mask)
        x = x + self.mlp(self.ln_2(x))
        return x

class Transformer(nn.Module):
    def __init__(self, width: int, layers: int, heads: int, attn_mask: torch.Tensor = None):
        super().__init__()
        self.width = width
        self.layers = layers
        self.resblocks:Iterable[ResidualAttentionBlock] = nn.ModuleList([ResidualAttentionBlock(width, heads, attn_mask) for _ in range(layers)])
        

    def forward(self, x: torch.Tensor,padding_mask: torch.Tensor):
        for block in self.resblocks:
            x = block(x,padding_mask)
        return x


class TextEncoder(nn.Module):
    def __init__(self,context_length,transformer_width,transformer_layers,transformer_heads,vocab_size,embed_dim):
        super().__init__()

        self.context_length = context_length
        self.vocab_size = vocab_size

        self.transformer = Transformer(
            width=transformer_width,
            layers=transformer_layers,
            heads=transformer_heads,
            attn_mask=self.build_attention_mask()
        )

        self.token_embedding = nn.Embedding(vocab_size, transformer_width)

        self.positional_embedding = nn.Parameter(torch.randn(context_length, transformer_width))
        self.ln_final = LayerNorm(transformer_width)
        self.text_projection = nn.Parameter(torch.randn(transformer_width, embed_dim))
    
    @property
    def dtype(self):
        return torch.float32
    
    def build_attention_mask(self):
        # lazily create causal attention mask, with full attention between the vision tokens
        # pytorch uses additive attention mask; fill with -inf
        mask = torch.empty(self.context_length, self.context_length)
        mask.fill_(float("-inf"))
        mask.triu_(1)  # zero out the lower diagonal
        return mask
    
    def forward(self,text):
        x = self.token_embedding(text).type(self.dtype)  # [batch_size, n_ctx, d_model]

        padding_mask = (text == 50257)
        padding_mask_float = padding_mask.to(dtype=torch.float32)  # float
        padding_mask_float = padding_mask_float.masked_fill(padding_mask_float == 1, float('-inf'))
        padding_mask_float = padding_mask_float.masked_fill(padding_mask_float == 0, 0.0)

        x = x + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x,padding_mask_float)
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x).type(self.dtype)

        # x.shape = [batch_size, n_ctx, transformer.width]
        # take features from the eot embedding (eot_token is the highest number in each sequence)
        x = x[torch.arange(x.shape[0]), text.argmax(dim=-1)] @ self.text_projection

        return x