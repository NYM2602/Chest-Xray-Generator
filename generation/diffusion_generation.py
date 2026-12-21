import torch


def schedule(model):
    device = next(model.parameters()).device
    beta = torch.linspace(1e-4, 0.02, model.steps, device=device)
    alpha = 1 - beta
    return beta, alpha, alpha.cumprod(0)


def sample(model, labels, rng, progress):
    beta, alpha, cumulative = schedule(model)
    shape = (len(labels), 1, 64, 64)
    def noise():
        return torch.randn(shape, device=labels.device, generator=rng)
    x = noise()
    for t in reversed(range(model.steps)):
        prediction = model(x, torch.full_like(labels, t))
        x = (x - (1 - alpha[t]) / (1 - cumulative[t]).sqrt() * prediction) / alpha[t].sqrt()
        if t:
            x += beta[t].sqrt() * noise()
        if t % 20 == 0 and progress:
            progress((model.steps - t) / model.steps)
    return (x.clamp(-1, 1) + 1) / 2
