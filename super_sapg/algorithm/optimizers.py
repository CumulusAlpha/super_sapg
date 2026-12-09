"""Build fused/capturable Adam optimizers for training modules."""

import torch


def build_optimizers(module, lr, *, capturable, betas=(0.9, 0.999)):
    parameters = list(module.parameters())
    device = parameters[0].device
    if capturable:
        lr = torch.tensor(lr, device=device)
    options = dict(lr=lr, betas=betas, fused=device.type == "cuda", capturable=capturable)
    return {"adam": torch.optim.Adam(parameters, **options)}
