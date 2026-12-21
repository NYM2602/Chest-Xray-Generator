def sample(model, labels, rng, progress):
    return model.generate(labels, generator=rng)
