# ALE: Audio-Language Embeddings

ALE is a contrastive audio-text model designed to learn a shared embedding space between audio signals and natural language descriptions. The model uses an audio encoder and a text encoder trained with a symmetric contrastive loss, allowing it to perform audio-text retrieval, zero-shot audio classification, and transfer learning through audio encoder fine-tuning.

## Architecture

The model follows a dual-encoder architecture. Audio inputs are transformed into log-mel spectrograms and encoded with an audio transformer, while text inputs are tokenized and encoded with a text transformer. Both representations are projected into the same embedding space and optimized using contrastive learning.

<p align="center">
  <img src="assets/aproach.png" alt="ALE architecture" width="700">
</p>

## Features

* Contrastive audio-text pretraining.
* Audio-to-text and text-to-audio retrieval.
* Zero-shot audio classification.
* Fine-tuning for downstream audio classification tasks.
* Support for log-mel spectrogram audio preprocessing.

## Setup

Clone the repository:

```bash
git clone https://github.com/jahzeel-ulises/ALE.git
cd ALE
```

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install the Python dependencies:

```bash
pip install -r requirements.txt
```

ALE requires **FFmpeg** for audio loading and preprocessing. Make sure it is installed on your system.

On Ubuntu/Debian:

```bash
sudo apt update
sudo apt install ffmpeg
```

On Arch Linux:

```bash
sudo pacman -S ffmpeg
```

On macOS:

```bash
brew install ffmpeg
```

You can verify the installation with:

```bash
ffmpeg -version
```

## Pretrained Model

If the pretrained model is included with Git LFS, make sure Git LFS is installed before cloning or pulling the repository:

```bash
git lfs install
git lfs pull
```

The pretrained model can be placed under:

```text
pretrained_models/
└── ALE_pretrained.pth
```

## Training

To train the contrastive audio-text model:

```bash
python training_ale.py
```

## Fine-tuning

To fine-tune the audio encoder on a downstream classification dataset:

```bash
python fine_tunee_ale.py
```

## License

This project is licensed under the MIT License.

Datasets and external models used in this project are subject to their respective licenses.

