import torch


def sample(model, labels, rng, progress):
    z = torch.randn(len(labels), model.latent_dim, device=labels.device, generator=rng)
    return model.decode(z, labels)
