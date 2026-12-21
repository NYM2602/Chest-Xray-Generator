import torch
from torch import nn
import torch.nn.functional as F

from generation.diffusion_generation import schedule
@torch.no_grad()
def diffusion_occlusion_sensitivity(model, clean_image, timestep, patch_size=8, stride=4, seed=0):
    DEVICE = device = next(model.parameters()).device
    clean_image = clean_image.unsqueeze(0).to(device)                  # (1, 1, H, W)
    _, _, cumulative = schedule(model)
    timestep_tensor = torch.tensor([timestep], device=device)

    generator = torch.Generator(device=device).manual_seed(seed)
    noise = torch.randn(clean_image.shape, device=device, generator=generator)
    noisy_image = (
        cumulative[timestep].sqrt() * clean_image
        + (1 - cumulative[timestep]).sqrt() * noise
    )

    original_prediction = model(noisy_image, timestep_tensor)
    baseline_value = noisy_image.mean()

    # Build every occluded version of the noisy image
    occluded_images, patch_positions = [], []
    height, width = noisy_image.shape[-2:]
    for top in range(0, height - patch_size + 1, stride):
        for left in range(0, width - patch_size + 1, stride):
            occluded = noisy_image.clone()
            occluded[:, :, top:top + patch_size, left:left + patch_size] = baseline_value
            occluded_images.append(occluded)
            patch_positions.append((top, left))
    occluded_images = torch.cat(occluded_images)

    #how much did the predicted noise change
    heatmap = torch.zeros(height, width, device=device)
    overlap_counts = torch.zeros_like(heatmap)
    batch_size = 8
    for start in range(0, len(occluded_images), batch_size):
        batch = occluded_images[start:start + batch_size]
        batch_timesteps = timestep_tensor.repeat(len(batch))
        occluded_prediction = model(batch, batch_timesteps)
        change_per_image = (occluded_prediction - original_prediction).square().mean(dim=(1, 2, 3))

        for offset, change in enumerate(change_per_image):
            top, left = patch_positions[start + offset]
            heatmap[top:top + patch_size, left:left + patch_size] += change
            overlap_counts[top:top + patch_size, left:left + patch_size] += 1

    heatmap = heatmap / overlap_counts.clamp_min(1)                    # average over overlapping patches
    return (heatmap / heatmap.max().clamp_min(1e-8)).cpu()             # normalize to [0, 1]
