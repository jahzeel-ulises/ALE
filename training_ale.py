import polars as pl
import torch
import numpy as np
import torch.nn.functional as F
from ALE import tokenize
from torch.utils.data import Dataset
from ALE import log_mel_spectrogram, pad_or_trim
from ALE import AudioEncoder
from ALE import TextEncoder
from torch.utils.data import DataLoader
import numpy as np
import math
from torch.optim import AdamW
from torch.amp import autocast,GradScaler

class ALEDataset(Dataset):
    def __init__(self, dataset, sample_rate=16000, n_mels=80):
        #Lista de audios y sample_rate
        self.dataset = dataset
        self.sample_rate = sample_rate
        self.n_mels = n_mels
    
    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        
        #Get audio information
        audio_name = self.dataset["audio_filename"].item(idx)

        #Hacemos la carga del audio
        # mel = log_mel_spectrogram(audio_name,n_mels=80,padding=176000)
        # mel_segment = pad_or_trim(mel,1010-3)
        mel = log_mel_spectrogram("/home2/CLAP_freesound/freesound/train/scratch/freesound_new/"+audio_name,n_mels=80,padding=176000)
        mel_segment = pad_or_trim(mel,1010-3)

        #Procesamos texto
        if self.dataset["caption2"].item(idx):
            text = self.dataset["caption2"].item(idx)
        else:
            text = self.dataset["caption1"].item(idx)

        tokens = tokenize(text,context_length=77,truncate=True)[0]
        return mel_segment,tokens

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
        logit_scale = self.logit_scale.exp()
        logits_per_audio = logit_scale * audio_features @ text_features.t()
        logits_per_text = logits_per_audio.t()

        # shape = [global_batch_size, global_batch_size]
        return logits_per_audio, logits_per_text
    

freesound_meta = pl.read_csv("/home2/CLAP_freesound/freesound_meta.csv")
train_dataset = freesound_meta.filter(pl.col("audio_filename").str.starts_with("train/"))


device = "cuda"

torch_train_dataset = ALEDataset(train_dataset)
train_dataloader = DataLoader(dataset=torch_train_dataset,batch_size=332,num_workers=8,shuffle=True)

model = ALE().to(device)
d_model = 512
num_epochs = 10
warmup_steps = 500
steps = num_epochs * len(train_dataloader)

def lr_lambda(step):
    if step < warmup_steps:
        return step / warmup_steps
    progress = (step - warmup_steps) / float(steps - warmup_steps)
    return 0.5 * (1 + math.cos(math.pi * progress))

optimizer = AdamW(model.parameters(), lr=1e-4, betas=(0.9, 0.98), eps=1e-9,weight_decay=0.01)
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
scaler = GradScaler()

history_loss = []

for epoch in range(num_epochs):
    print(f"\n===== EPOCH {epoch+1}/{num_epochs} =====")
    total_loss = 0.0

    for step_i, (audio, text) in enumerate(train_dataloader):
        audio, text = audio.to(device), text.to(device)

        optimizer.zero_grad()
        with autocast(dtype=torch.float16,device_type="cuda"):
            logits_per_audio, logits_per_text = model(audio, text)

            #Etiquetas
            batch_size = audio.size(0)
            labels = torch.arange(batch_size, device=audio.device)

            # Perdida contrastiva
            loss_audio = F.cross_entropy(logits_per_audio, labels)
            loss_text  = F.cross_entropy(logits_per_text,  labels)
            loss = (loss_audio + loss_text) / 2
        
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        total_loss += loss.item()

        if (step_i + 1) % 20 == 0:
                print(f"Batch {step_i+1}: loss={loss.item():.4f}")
    
    avg_loss = total_loss / len(train_dataloader )
    history_loss.append(avg_loss)
    print(f"Epoch [{epoch+1}/{num_epochs}] Final Loss: {avg_loss:.4f}")

    save_path = f"ALE_epoch_{epoch+1}.pth"
    torch.save(model.state_dict(), save_path)
    print(f"Modelo guardado: {save_path}")

torch.save(model.state_dict(), "ALE_pretrained.pth")

print(history_loss)