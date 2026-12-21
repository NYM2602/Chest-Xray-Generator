import torch
from torch import nn
import torch.nn.functional as F

class BiGANGenerator(nn.Module):
    def __init__(self, latent_dim, num_classes, channels):
        super().__init__()
        self.num_classes = num_classes
        self.fc = nn.Linear(latent_dim + num_classes, 512 * 4 * 4)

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
            nn.ConvTranspose2d(64, channels, 4, 2, 1),
            nn.Sigmoid()  # Because ToTensor() outputs [0, 1]
        )

    def forward(self, noise, labels):
        label_onehot = F.one_hot(labels, num_classes=self.num_classes).float()
        x = torch.cat([noise, label_onehot], dim=1)
        x = self.fc(x)
        x = x.view(-1, 512, 4, 4)
        return self.main(x)

class BiGANEncoder(nn.Module):
    def __init__(self, latent_dim, num_classes, channels):
        super().__init__()
        self.num_classes = num_classes

        self.main = nn.Sequential(
            # 64x64 -> 32x32
            nn.Conv2d(channels + num_classes, 64, 4, 2, 1),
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

        # 512x4x4 -> latent_dim
        self.fc = nn.Linear(512 * 4 * 4, latent_dim)

    def forward(self, image, labels):
        label_map = F.one_hot(labels, num_classes=self.num_classes).float()
        label_map = label_map[:, :, None, None].expand(-1, -1, image.size(2), image.size(3))
        x = torch.cat([image, label_map], dim=1)
        x = self.main(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

class BiGANDiscriminator(nn.Module):
    def __init__(self, latent_dim, num_classes, channels):
        super().__init__()
        self.num_classes = num_classes

        self.img_net = nn.Sequential(
            # 64x64 -> 32x32
            nn.Conv2d(channels + num_classes, 64, 4, 2, 1),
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

        self.z_net = nn.Sequential(
            nn.Linear(latent_dim + num_classes, 512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, 512),
            nn.LeakyReLU(0.2, inplace=True)
        )

        self.joint_net = nn.Sequential(
            nn.Linear(512 * 4 * 4 + 512, 512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, 1)
        )

    def forward(self, image, z, labels):
        label_map = F.one_hot(labels, num_classes=self.num_classes).float()
        label_map_2d = label_map[:, :, None, None].expand(-1, -1, image.size(2), image.size(3))

        x_img = torch.cat([image, label_map_2d], dim=1)
        x_img = self.img_net(x_img).view(image.size(0), -1)

        x_z = torch.cat([z, label_map], dim=1)
        x_z = self.z_net(x_z)

        joint = torch.cat([x_img, x_z], dim=1)
        return self.joint_net(joint).view(-1)
