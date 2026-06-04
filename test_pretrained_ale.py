import polars as pl
import torch
import numpy as np
from ALE import tokenize
from ALE import log_mel_spectrogram, pad_or_trim
from ALE import AudioEncoder
from ALE import TextEncoder
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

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

    def encode_audio(self,audio):
        audio_features = self.audio_encoder(audio)
        audio_features = audio_features / audio_features.norm(dim=1, keepdim=True)
        return audio_features

    def encode_text(self,text):
        text_features = self.text_encoder(text)
        text_features = text_features / text_features.norm(dim=1, keepdim=True)
        return text_features


def top1_accuracy(scores,labels):
    """
    scores: matriz N x C
            donde cada fila i trae los scores para las C clases.
            Se asume que la clase correcta de i es la clase i.
    
    Devuelve:
        accuracy_top1, ranks
    """

    # predicción = clase con score más alto
    pred = np.argmax(scores, axis=1)

    # correctas: predicción == clase real
    hits = (pred == labels)

    # accuracy top-1
    accuracy = hits.mean()

    # rank del correcto (por si quieres analizarlo)
    # rank = posición de la clase correcta dentro del ranking
    ranked = np.argsort(-scores, axis=1)
    matches = (ranked == labels[:, None])
    ranks = np.argmax(matches, axis=1)

    return accuracy, ranks

def recall_at_k(scores, labels, k):
    ranked = np.argsort(-scores, axis=1)
    hits = (ranked[:, :k] == labels[:, None]).any(axis=1)
    return hits.mean()


meta_esc50 = pl.read_csv("/home2/ESC-50-master/meta/esc50.csv")

esc50_with_text = meta_esc50.with_columns(
    (
        (pl.lit("This is a sound of ") + pl.col("category"))
        .str.replace_all("_", " ")
    ).alias("clase_full")
)

df_esc50_with_text = esc50_with_text.to_pandas()

labels,classes = df_esc50_with_text["clase_full"].factorize()

queries = tokenize(classes).to("cuda")

PATH = "pretrained_models/retake_train/ALE_pretrained.pth"
model = ALE()
model.load_state_dict(torch.load(PATH))
model = model.to("cuda")

model.eval()

with torch.no_grad():

    text_embbedigs = model.encode_text(queries).cpu().numpy()
    all_embeddings_audio = torch.empty((0,384)).to("cuda")

    for filename in df_esc50_with_text["filename"]:
        mel = log_mel_spectrogram("/home2/ESC-50-master/audio/"+filename,n_mels=80,padding=176000)
        mel_segment = pad_or_trim(mel,1010-3).to("cuda")
        
        audio_embedding = model.encode_audio(mel_segment.unsqueeze(dim=0))
        all_embeddings_audio = torch.cat((all_embeddings_audio,audio_embedding),dim=0)

    scores = cosine_similarity(all_embeddings_audio.cpu().numpy(),text_embbedigs)

    acc, ranks = top1_accuracy(scores,labels)

    print("Top-1 Accuracy ESC-50:", acc)
    print("Rangos de las clases correctas (primeros 20):", ranks[:20])

    r1 = recall_at_k(scores, labels, k=1)
    r5 = recall_at_k(scores, labels, k=5)
    r10 = recall_at_k(scores, labels, k=10)

    print("Recall@1:", r1)
    print("Recall@5:", r5)
    print("Recall@10:", r10)