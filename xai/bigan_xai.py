import torch


@torch.inference_mode()
def reconstruct(model, image, label):
    if not hasattr(model, 'encoder'):
        raise ValueError('BiGAN reconstruction requires encoder_state_dict in the checkpoint.')
    x = image.unsqueeze(0).to(next(model.parameters()).device)
    y = torch.tensor([label], device=x.device)
    reconstruction = model(model.encoder(x, y), y)
    return reconstruction.cpu().squeeze(), (x - reconstruction).abs().cpu().squeeze()
