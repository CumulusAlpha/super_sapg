"""Use decoupled weight decay on intermediate MLP weight matrices."""

import torch
from torch import nn


def build_optimizers(module, lr, *, capturable, hidden_weight_decay, betas=(0.9, 0.999)):
    parameters = list(module.parameters())
    device = parameters[0].device
    hidden_ids = set()
    if hidden_weight_decay:
        for sequence in module.modules():
            if isinstance(sequence, nn.Sequential):
                linear = [layer for layer in sequence if isinstance(layer, nn.Linear)]
                hidden_ids.update(id(layer.weight) for layer in linear[1:-1])

    hidden = [parameter for parameter in parameters if id(parameter) in hidden_ids]
    rest = [parameter for parameter in parameters if id(parameter) not in hidden_ids]
    if capturable:
        lr = torch.tensor(lr, device=device)
    options = dict(lr=lr, betas=betas, fused=device.type == "cuda", capturable=capturable)
    optimizers = {"adam": torch.optim.Adam(rest, **options)}
    if hidden:
        optimizers["adamw"] = torch.optim.AdamW(hidden, weight_decay=hidden_weight_decay, **options)
    return optimizers
