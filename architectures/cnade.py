import torch
from torch import nn
import torch.nn.functional as F

# 2. Conditional NADE model
class ConditionalNADE(nn.Module):
    def __init__(self, image_size=64, hidden_dim=128, num_classes=4):
        super().__init__()
        self.num_pixels = image_size * image_size
        self.image_size = image_size
        self.W = nn.Parameter(torch.randn(hidden_dim, self.num_pixels) * 0.01)
        self.V = nn.Parameter(torch.randn(self.num_pixels, hidden_dim) * 0.01)
        self.hidden_bias = nn.Parameter(torch.zeros(hidden_dim))
        self.pixel_bias = nn.Parameter(torch.zeros(self.num_pixels))
        self.label_embedding = nn.Embedding(num_classes, hidden_dim)

    def forward(self, images, labels):
        x = images.flatten(1)
        weighted_pixels = x.unsqueeze(1) * self.W.unsqueeze(0)
        prefix_sum = weighted_pixels.cumsum(dim=2)
        prefix_sum = torch.cat(
            [torch.zeros_like(prefix_sum[:, :, :1]), prefix_sum[:, :, :-1]], dim=2
        )
        hidden = torch.sigmoid(
            self.hidden_bias + self.label_embedding(labels)[:, None, :]
            + prefix_sum.transpose(1, 2)
        )
        return (hidden * self.V[None, :, :]).sum(dim=2) + self.pixel_bias

    @torch.no_grad()
    def generate(self, labels, generator=None):
        batch_size = len(labels)
        x = torch.zeros(batch_size, self.num_pixels, device=labels.device)
        hidden_input = self.hidden_bias + self.label_embedding(labels)
        for i in range(self.num_pixels):
            hidden = torch.sigmoid(hidden_input)
            logits = (hidden * self.V[i]).sum(dim=1) + self.pixel_bias[i]
            x[:, i] = torch.bernoulli(torch.sigmoid(logits), generator=generator)
            hidden_input += self.W[:, i] * x[:, i:i+1]
        return x.view(batch_size, 1, self.image_size, self.image_size)
