import torch


@torch.inference_mode()
def interpolate(model, label, seed, count=5):
    device = next(model.parameters()).device
    rng = torch.Generator(device=device).manual_seed(seed)
    start, end = torch.randn(2, model.latent_dim, device=device, generator=rng)
    t = torch.linspace(0, 1, count, device=device)[:, None]
    return model(torch.lerp(start, end, t), torch.full((count,), label, device=device)).cpu()
