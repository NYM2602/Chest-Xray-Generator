def sample(model, labels, rng, progress):
    return model.sample(labels, generator=rng)
