import torch


@torch.inference_mode()
def interpolate(model, label, seed, count=5):
    device = next(model.parameters()).device
    rng = torch.Generator(device=device).manual_seed(seed)
    start, end = torch.randn(2, model.latent_dim, device=device, generator=rng)
    t = torch.linspace(0, 1, count, device=device)[:, None]
    return model(torch.lerp(start, end, t), torch.full((count,), label, device=device)).cpu()


@torch.inference_mode()
def interpolation_change(model, label, latents, originals):
    """Mean absolute output change along each original vector's path to zero."""
    device = next(model.parameters()).device
    z = latents.to(device)
    labels = torch.full((len(z),), label, device=device, dtype=torch.long)
    baseline = originals.to(device)
    delta = torch.zeros_like(baseline)
    # Evaluate one step at a time to keep peak memory to a single batch.
    for scale in (0.75, 0.5, 0.25, 0.0):
        delta += (model(z * scale, labels) - baseline).abs()
    return (delta / 4).cpu()
