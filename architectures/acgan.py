import torch
from torch import nn
import torch.nn.functional as F

class ACGAN_Generator(nn.Module):
    def __init__(self, latent_dim, num_classes, channels):
        super().__init__()

        self.label_embedding = nn.Embedding(
            num_classes, num_classes
        )

        self.fc = nn.Sequential(
            nn.Linear(latent_dim + num_classes, 512 * 4 * 4),
            nn.BatchNorm1d(512 * 4 * 4),
            nn.ReLU(True)
        )

        self.main = nn.Sequential(
            # 4x4 -> 8x8
            nn.ConvTranspose2d(512, 256, 4, 2, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(True),

            # 8x8 -> 16x16
            nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(True),

            # 16x16 -> 32x32
            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(True),

            # 32x32 -> 64x64
            nn.ConvTranspose2d(64, channels, 4, 2, 1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, noise, labels):
        label_embedding = self.label_embedding(labels)
        x = torch.cat(
            [noise, label_embedding],
            dim=1
        )

        x = self.fc(x)
        x = x.view(x.size(0), 512, 4, 4)
        image = self.main(x)
        return image

class ACGAN_Discriminator(nn.Module):
    def __init__(self, num_classes, channels):
        super().__init__()

        self.main = nn.Sequential(
            # 64x64 -> 32x32
            nn.Conv2d(channels, 64, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),

            # 32x32 -> 16x16
            nn.Conv2d(64, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),

            # 16x16 -> 8x8
            nn.Conv2d(128, 256, 4, 2, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),

            # 8x8 -> 4x4
            nn.Conv2d(256, 512, 4, 2, 1, bias=False),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True)
        )

        # Real / Fake prediction
        self.source_head = nn.Conv2d(512, 1, 4, 1, 0)

        # Class prediction
        self.class_head = nn.Conv2d(512, num_classes, 4, 1, 0)

    def forward(self, image):
        features = self.main(image)
        source_output = self.source_head(features).view(-1)
        class_output = self.class_head(features).view(
            image.size(0), -1
        )
        return source_output, class_output
