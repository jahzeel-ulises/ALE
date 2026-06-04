import os
import json
import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from tqdm import tqdm

from TAP import AudioEncoder, log_mel_spectrogram, pad_or_trim


# =========================
# CONFIG
# =========================

CSV_PATH = "/home/ulises/urban_dataset.csv"
AUDIO_ROOT = "/home/ulises/UrbanSound8K/audio"
PRETRAINED_PATH = "/home/ulises/proyecto-residencia/pretrained_models/retake_train/ALE_pretrained.pth"

OUTPUT_DIR = "/home/ulises/proyecto-residencia/fine_tune_urban"

EPOCHS = 100
BATCH_SIZE = 16
LR = 1e-5

N_MELS = 80
PADDING = 176000
TARGET_FRAMES = 1007

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# =========================
# DATASET
# =========================

class AudioEmotionDataset(Dataset):
    def __init__(self, df, label_to_id):
        self.df = df
        self.label_to_id = label_to_id

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        filename = self.df["Filename"].item(idx)
        label = self.df["Label"].item(idx)

        audio_path = os.path.join(AUDIO_ROOT, filename)

        mel = log_mel_spectrogram(
            audio_path,
            n_mels=N_MELS,
            padding=PADDING
        )

        mel = pad_or_trim(mel, TARGET_FRAMES)
        mel = mel.float()

        y = torch.tensor(self.label_to_id[label], dtype=torch.long)

        return mel, y


# =========================
# MODEL
# =========================

class AudioClassifier(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        self.audio_encoder = AudioEncoder(
            n_mels=80,
            n_ctx=505,
            embed_dim=384,
            n_state=384,
            n_head=4,
            n_layer=6
        )

        self.classifier = nn.Linear(384, num_classes)

    def encode_audio(self, audio):
        audio_features = self.audio_encoder(audio)
        audio_features = audio_features / audio_features.norm(dim=1, keepdim=True)
        return audio_features

    def forward(self, audio):
        audio_features = self.encode_audio(audio)
        logits = self.classifier(audio_features)
        return logits


# =========================
# LOAD PRETRAINED AUDIO
# =========================

def load_pretrained_audio(model, checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)

    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    audio_state_dict = {}

    for key, value in state_dict.items():
        if key.startswith("audio_encoder."):
            new_key = key.replace("audio_encoder.", "")
            audio_state_dict[new_key] = value

    model.audio_encoder.load_state_dict(audio_state_dict, strict=False)

    return model


# =========================
# MAIN
# =========================

os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pl.read_csv(CSV_PATH)

labels = df["Label"].to_list()

encoder = LabelEncoder()
encoder.fit(labels)

label_to_id = {
    label: int(i)
    for i, label in enumerate(encoder.classes_)
}

id_to_label = {
    int(i): label
    for i, label in enumerate(encoder.classes_)
}

with open(os.path.join(OUTPUT_DIR, "label_to_id.json"), "w") as f:
    json.dump(label_to_id, f, indent=4)

with open(os.path.join(OUTPUT_DIR, "id_to_label.json"), "w") as f:
    json.dump(id_to_label, f, indent=4)

train_pd, test_pd = train_test_split(
    df.to_pandas(),
    test_size=0.2,
    random_state=42,
    stratify=labels
)

train_df = pl.from_pandas(train_pd)
test_df = pl.from_pandas(test_pd)

train_df.write_csv(os.path.join(OUTPUT_DIR, "train_split.csv"))
test_df.write_csv(os.path.join(OUTPUT_DIR, "test_split.csv"))

train_dataset = AudioEmotionDataset(train_df, label_to_id)
test_dataset = AudioEmotionDataset(test_df, label_to_id)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

model = AudioClassifier(num_classes=len(label_to_id)).to(DEVICE)

model = load_pretrained_audio(model, PRETRAINED_PATH)

for param in model.audio_encoder.parameters():
    param.requires_grad = False

optimizer = AdamW(model.classifier.parameters(), lr=LR)

history = []

for epoch in range(1, EPOCHS + 1):
    model.train()

    train_loss = 0.0
    correct = 0
    total = 0

    for audio, labels in tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}"):
        audio = audio.to(DEVICE)
        labels = labels.to(DEVICE)

        logits = model(audio)
        loss = F.cross_entropy(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

        preds = torch.argmax(logits, dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    avg_train_loss = train_loss / len(train_loader)
    train_acc = correct / total

    model.eval()

    test_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for audio, labels in test_loader:
            audio = audio.to(DEVICE)
            labels = labels.to(DEVICE)

            logits = model(audio)
            loss = F.cross_entropy(logits, labels)

            test_loss += loss.item()

            preds = torch.argmax(logits, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    avg_test_loss = test_loss / len(test_loader)
    test_acc = correct / total

    print(
        f"Epoch {epoch} | "
        f"Train Loss: {avg_train_loss:.4f} | "
        f"Train Acc: {train_acc:.4f} | "
        f"Test Loss: {avg_test_loss:.4f} | "
        f"Test Acc: {test_acc:.4f}"
    )

    history.append({
        "epoch": epoch,
        "train_loss": avg_train_loss,
        "train_acc": train_acc,
        "test_loss": avg_test_loss,
        "test_acc": test_acc
    })

    pl.DataFrame(history).write_csv(
        os.path.join(OUTPUT_DIR, "loss_history.csv")
    )

    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "label_to_id": label_to_id,
            "id_to_label": id_to_label,
            "train_loss": avg_train_loss,
            "test_loss": avg_test_loss,
            "train_acc": train_acc,
            "test_acc": test_acc,
        },
        os.path.join(OUTPUT_DIR, f"checkpoint_epoch_{epoch}.pt")
    )

print("Entrenamiento terminado.")