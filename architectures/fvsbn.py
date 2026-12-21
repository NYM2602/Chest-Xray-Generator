import torch
from torch import nn
import torch.nn.functional as F

class ConditionalFVSBN(nn.Module):

    def __init__(self, image_size, num_classes):
        super().__init__()

        self.image_size = image_size
        self.num_pixels = image_size ** 2
        self.num_classes = num_classes

        self.weight = nn.Parameter(torch.zeros(self.num_pixels, self.num_pixels))
        self.bias = nn.Parameter(torch.zeros(self.num_pixels))
        self.class_bias = nn.Embedding(num_classes, self.num_pixels)

        nn.init.zeros_(self.class_bias.weight)

    def masked_weight(self):
        return torch.tril(self.weight, diagonal=-1)

    def forward(self, images, labels):
        x = images.flatten(start_dim=1)
        logits = F.linear(x, self.masked_weight(), self.bias)

        return logits + self.class_bias(labels)

    @torch.inference_mode()
    def sample(self, labels, generator=None):
        self.eval()

        device = self.weight.device
        labels = labels.to(device)
        batch_size = labels.size(0)

        images = torch.zeros(batch_size, self.num_pixels, device=device)
        logits = (self.bias + self.class_bias(labels)).clone()

        weights = self.weight.T.contiguous()
        noise = torch.rand(batch_size, self.num_pixels, device=device, generator=generator)

        for i in range(self.num_pixels):
            prob = torch.sigmoid(logits[:, i])
            pixel = (noise[:, i] < prob).float()

            images[:, i] = pixel

            if i + 1 < self.num_pixels:
                logits[:, i + 1:] += pixel.unsqueeze(1) * weights[i, i + 1:]

        return images.view(batch_size, 1, self.image_size, self.image_size)
