import torch
from torch import nn
import torch.nn.functional as F

@torch.no_grad()
def cvae_occlusion_sensitivity(model, image, label, patch_size=8, stride=4):
    DEVICE = device = next(model.parameters()).device
    image = image.unsqueeze(0).to(DEVICE)
    label = torch.tensor([label], dtype=torch.long, device=DEVICE)
    original_mu, original_logvar = model.encode(image, label)
    height, width = image.shape[-2:]
    heatmap = torch.zeros(height, width, device=DEVICE)
    counts = torch.zeros_like(heatmap)
    patches, positions = [], []
    baseline = image.mean()
    for y in range(0, height - patch_size + 1, stride):
        for x in range(0, width - patch_size + 1, stride):
            occluded = image.clone()
            occluded[:, :, y:y+patch_size, x:x+patch_size] = baseline
            patches.append(occluded)
            positions.append((y, x))
    occluded_images = torch.cat(patches)
    for start in range(0, len(patches), 64):
        batch = occluded_images[start:start + 64]
        mu, logvar = model.encode(batch, label.repeat(len(batch)))
        scores = 0.5 * (logvar - original_logvar +
            (original_logvar.exp() + (original_mu - mu).square()) / logvar.exp() - 1).sum(dim=1)
        for i, score in enumerate(scores.clamp_min(0)):
            y, x = positions[start + i]
            heatmap[y:y+patch_size, x:x+patch_size] += score
            counts[y:y+patch_size, x:x+patch_size] += 1
    heatmap = heatmap / counts.clamp_min(1)
    return (heatmap / heatmap.max().clamp_min(1e-8)).cpu()
