import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ConvBlock, self).__init__()
        
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)
        return x

class CNN14_Embedding(nn.Module):
    def __init__(self, in_channels=3, embedding_dim=384):
        super(CNN14_Embedding, self).__init__()
        
        # Bloques convolucionales
        self.block1 = ConvBlock(in_channels, 64)
        self.block2 = ConvBlock(64, 128)
        self.block3 = ConvBlock(128, 256)
        self.block4 = ConvBlock(256, 512)
        self.block5 = ConvBlock(512, 1024)
        self.block6 = ConvBlock(1024, 2048)
        
        # Transformacion a espacio de embeddings.
        self.fc1 = nn.Linear(2048, 2048)
        self.relu = nn.ReLU()
        
        # Proyeccion a espacio multimodal.
        self.fc_embedding = nn.Linear(2048, embedding_dim)

    def forward(self, x):
        # x shape: (Batch, 3, 80, 1010)
        
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.block6(x) # Shape: (Batch, 2048, F', T')
        
        # --- Global Pooling (Mean + Max es lo estándar en PANNs, aquí uso Mean simple) ---
        # Promedio sobre frecuencia (dim 2) y tiempo (dim 3)
        x = torch.mean(x, dim=3) 
        x = torch.mean(x, dim=2) 
        # Shape: (Batch, 2048)
        
        # --- Capas Densas ---
        x = self.fc1(x)
        x = self.relu(x)
        
        # Proyección al espacio de 384 dimensiones
        embedding = self.fc_embedding(x)
        
        return embedding