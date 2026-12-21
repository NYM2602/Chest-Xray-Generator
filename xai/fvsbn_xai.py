def dependencies(model, image, target):
    weights = model.weight[target].detach().cpu().clone()
    weights[target:] = 0
    weights = weights.reshape(model.image_size, model.image_size)
    return weights, weights * (image.squeeze().cpu() >= model.threshold)
