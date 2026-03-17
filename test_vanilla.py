import os
import warnings
import torch
import torch.nn as nn
from torch.export import export
from torchao.quantization.pt2e.quantize_pt2e import prepare_pt2e, convert_pt2e
from torchao.quantization.pt2e.quantizer.x86_inductor_quantizer import (
    X86InductorQuantizer,
    get_default_x86_inductor_quantization_config,
)

warnings.filterwarnings("ignore")

SAVE_DIR = "/home/mazzalore/PycharmProjects/vanilla_quantization/quantized_models"
os.makedirs(SAVE_DIR, exist_ok=True)


class VanillaModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(32, 64)
        self.fc2 = nn.Linear(64, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.pool(x).flatten(1)
        x = self.relu(self.fc1(x))
        return self.fc2(x)


model = VanillaModel().eval()
example = (torch.randn(1, 3, 32, 32),)
float_param_bytes = sum(p.numel() * 4 for p in model.parameters())
print(f"Params: {sum(p.numel() for p in model.parameters()):,} ({float_param_bytes / 1024:.1f} KB)")

exported_model = export(model, example).module()
quantizer = X86InductorQuantizer()
quantizer.set_global(get_default_x86_inductor_quantization_config())
prepared = prepare_pt2e(exported_model, quantizer)
with torch.no_grad():
    for _ in range(50):
        prepared(torch.randn(1, 3, 32, 32))

quantized = convert_pt2e(prepared)

sd = quantized.state_dict()
print("\nFull state dict contents:")
for k, v in sd.items():
    print(f"  {k}: dtype={v.dtype}, shape={list(v.shape)}, numel={v.numel()}")

print("\nUsing torch.export.save (only saves graph-referenced tensors):")
quantized_ep = export(quantized, example, strict=False)
ep_path = os.path.join(SAVE_DIR, "vanilla_quantized.pt2")
torch.export.save(quantized_ep, ep_path)
ep_size = os.path.getsize(ep_path) / 1024
print(f"File size: {ep_size:.1f} KB")
print(f"Float32 params: {float_param_bytes / 1024:.1f} KB")
print(f"Compression: {float_param_bytes / 1024 / ep_size:.1f}x")

loaded_ep = torch.export.load(ep_path)
with torch.no_grad():
    loaded_out = loaded_ep.module()(*example)
    diff = (model(*example) - loaded_out).abs()
    print(f"Max diff vs float: {diff.max().item():.6f}")

print("DONE")