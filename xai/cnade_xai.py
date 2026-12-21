import torch
from torch import nn
import torch.nn.functional as F

# 5. Integrated Gradients for one target pixel

def nade_integrated_gradients(model, image, label, target_pixel, steps=20):
    DEVICE = device = next(model.parameters()).device
    x = (image.to(DEVICE).flatten() >= 0.5).float()
    prefix = x[:target_pixel]
    baseline = torch.zeros_like(prefix)
    total_gradient = torch.zeros_like(prefix)
    label = torch.tensor([int(label)], device=DEVICE)

    for alpha in torch.linspace(0, 1, steps, device=DEVICE):
        current = (baseline + alpha * (prefix - baseline)).detach().requires_grad_(True)
        hidden_input = model.hidden_bias + model.label_embedding(label)[0]
        hidden_input = hidden_input + model.W[:, :target_pixel] @ current
        hidden = torch.sigmoid(hidden_input)
        logit = (model.V[target_pixel] * hidden).sum() + model.pixel_bias[target_pixel]
        target = x[target_pixel]
        log_probability = -F.binary_cross_entropy_with_logits(logit, target)
        gradient = torch.autograd.grad(log_probability, current)[0]
        total_gradient += gradient

    attribution = (prefix - baseline) * total_gradient / steps
    heatmap = torch.zeros(model.num_pixels, device=DEVICE)
    heatmap[:target_pixel] = attribution
    return heatmap.view(model.image_size, model.image_size).detach().cpu()
