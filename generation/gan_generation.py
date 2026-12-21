import torch


def sample(model, labels, rng, progress, *, return_latents=False):
    z = torch.randn(len(labels), model.latent_dim, device=labels.device, generator=rng)
    images = model(z, labels)
    return (images, z) if return_latents else images
