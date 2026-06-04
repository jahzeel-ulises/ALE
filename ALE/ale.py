import torch
from .model import AudioEncoder
from .text_encoder import TextEncoder
import numpy as np

class ALE(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.audio_encoder = AudioEncoder(n_mels=80,n_ctx=505,embed_dim=384,n_state=384,n_head=4,n_layer=6)
        self.text_encoder = TextEncoder(context_length=77,transformer_width=384,transformer_layers=6,transformer_heads=4,vocab_size=50260,embed_dim=384)
        self.logit_scale = torch.nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
    
    def forward(self, audio, text):
        audio_features = self.audio_encoder(audio)
        text_features = self.text_encoder(text)

        # Normalización de los vectores
        audio_features = audio_features / audio_features.norm(dim=1, keepdim=True)
        text_features = text_features / text_features.norm(dim=1, keepdim=True)

        # Similaridad coseno como logits
        logit_scale = self.logit_scale.exp().float()
        logits_per_audio = logit_scale * audio_features @ text_features.t()
        logits_per_text = logits_per_audio.t()

        # shape = [global_batch_size, global_batch_size]
        return logits_per_audio, logits_per_text