import json
from pathlib import Path

import torch
import torch.nn as nn

from model import Linear


# Linear computes x @ W.T + b, full fine-tuning would update every number, LorRA freezes W and learns a correction B @ A beside it.
class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        base.requires_grad_(False)
        self.base = base
        out_features = base.out_features
        in_features = base.in_features
        self.A = nn.Parameter(torch.randn(rank, in_features, device=base.weight.device) / in_features**0.5)
        self.B = nn.Parameter(torch.zeros((out_features, rank), device=base.weight.device))
        self.scale = alpha / rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        correction = x.to(self.A.dtype) @ self.A.T @ self.B.T
        return self.base(x) + correction.to(x.dtype) * self.scale


def apply_lora(model, rank, alpha, match):
    model.requires_grad_(False) # Freeze model

    def is_match(name, module):
        return isinstance(module, (Linear, nn.Linear)) and name.rsplit(".", 1)[-1] in match

    pairs = [(name, module) for name, module in model.named_modules() if is_match(name, module)]
    for name, module in pairs:
        parent_path, _, attribute = name.rpartition(".")
        parent = model.get_submodule(parent_path) if parent_path else model
        setattr(parent, attribute, LoRALinear(module, rank, alpha))
    return [p for p in model.parameters() if p.requires_grad]


def save_lora_adapter(model, path):
    adapter = {name: tensor for name, tensor in model.state_dict().items() if name.endswith((".A", ".B"))}
    torch.save(adapter, Path(path) / "adapter.pt")



def save_adapter_spec(path, *, base_model, rank, alpha, projections, system=None):
    spec = {"base_model": base_model, "rank": rank, "alpha": alpha, "projections": list(projections), "file": "adapter.pt", "system": system}
    (Path(path) / "adapter.json").write_text(json.dumps(spec, indent=2, ensure_ascii=False), encoding="utf-8")
