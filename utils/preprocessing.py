import numpy as np
import torch
from PIL import Image, ImageOps


def preprocess(upload):
    upload.seek(0)
    with Image.open(upload) as source:
        if source.width * source.height > 24000000:
            raise ValueError("Please choose an image below 24 megapixels.")
        image = ImageOps.exif_transpose(source).convert("L").resize((64, 64), Image.Resampling.BILINEAR)
        return torch.from_numpy(np.array(image)).float().unsqueeze(0) / 255
