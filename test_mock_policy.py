import os
os.environ["TORCHINDUCTOR_FREEZING"] = "1"
import time
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.export import export
from torchao.quantization.pt2e.lowering import lower_pt2e_quantized_to_x86
from torchao.quantization.pt2e.quantize_pt2e import prepare_pt2e, convert_pt2e
from torchao.quantization.pt2e.quantizer.x86_inductor_quantizer import (
    X86InductorQuantizer,
    get_default_x86_inductor_quantization_config,
)
import torch._inductor.config as config
config.cpp_wrapper = True


warnings.filterwarnings("ignore")

SAVE_DIR = "/home/mazzalore/PycharmProjects/vanilla_quantization/quantized_models"


class CNNEncoder(nn.Module):
    def __init__(self, in_channels=3, embed_dim=256):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 32, 3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, stride=2, padding=1)
        self.conv4 = nn.Conv2d(128, 256, 3, stride=2, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.proj = nn.Linear(256, embed_dim)

    def forward(self, x):
        b, t, c, h, w = x.shape
        x = x.reshape(b * t, c, h, w)
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = F.relu(self.conv4(x))
        x = self.pool(x).flatten(1)
        x = self.proj(x)
        return x.reshape(b, t, -1)


class FlashAttentionBlock(nn.Module):
    def __init__(self, embed_dim=256, num_heads=8):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ff = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Linear(embed_dim * 4, embed_dim),
        )

    def forward(self, x):
        residual = x
        x = self.norm1(x)
        b, s, d = x.shape
        q = self.q_proj(x).reshape(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).reshape(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).reshape(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).reshape(b, s, d)
        x = residual + self.out_proj(attn)
        x = x + self.ff(self.norm2(x))
        return x


class TransformerDecoder(nn.Module):
    def __init__(self, embed_dim=256, num_heads=8, num_layers=6):
        super().__init__()
        self.layers = nn.ModuleList(
            [FlashAttentionBlock(embed_dim, num_heads) for _ in range(num_layers)]
        )
        self.pos_head = nn.Linear(embed_dim, 3)
        self.ori_head = nn.Linear(embed_dim, 3)
        self.grip_head = nn.Linear(embed_dim, 1)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.pos_head(x), self.ori_head(x), self.grip_head(x)


class MockPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.rgb_encoder = CNNEncoder(in_channels=3, embed_dim=1024)
        self.hand_encoder = CNNEncoder(in_channels=3, embed_dim=1024)
        self.token_embed = nn.Embedding(1000, 1024)
        self.fuse = nn.Linear(1024 * 3, 1024)
        self.decoder = TransformerDecoder(embed_dim=1024, num_heads=8, num_layers=16)

    def forward(self, agentview_rgb, eye_in_hand_rgb, token_ids):
        rgb_feat = self.rgb_encoder(agentview_rgb)
        hand_feat = self.hand_encoder(eye_in_hand_rgb)
        lang_feat = self.token_embed(token_ids).mean(dim=1, keepdim=True).expand_as(rgb_feat)
        fused = self.fuse(torch.cat([rgb_feat, hand_feat, lang_feat], dim=-1))
        return self.decoder(fused)


model = MockPolicy().eval()
print(f"Params: {sum(p.numel() for p in model.parameters()):,}")
print(f"Conv2d: {sum(1 for _, m in model.named_modules() if isinstance(m, nn.Conv2d))}")
print(f"Linear: {sum(1 for _, m in model.named_modules() if isinstance(m, nn.Linear))}")

agentview = torch.randn(128, 1, 3, 64, 64)
eye_in_hand = torch.randn(128, 1, 3, 64, 64)
token_ids = torch.randint(0, 1000, (1, 10))
example_inputs = (agentview, eye_in_hand, token_ids)

exported_model = export(model, example_inputs, strict=True).module()

quantizer = X86InductorQuantizer()
quantizer.set_global(get_default_x86_inductor_quantization_config())
prepared = prepare_pt2e(exported_model, quantizer)

with torch.no_grad():
    for _ in range(100):
        calib = (torch.randn_like(agentview), torch.randn_like(eye_in_hand), token_ids)
        prepared(*calib)

quantized = convert_pt2e(prepared)
#quantized = lower_pt2e_quantized_to_x86(quantized, example_inputs)

conv_nodes = [n for n in quantized.graph.nodes if n.op == "call_function" and "conv2d" in str(n.target)]
linear_nodes = [n for n in quantized.graph.nodes if n.op == "call_function" and "linear" in str(n.target)]


def has_dq_input(node):
    return any("dequantize" in str(a.target) for a in node.args if hasattr(a, "target"))


q_conv = sum(1 for n in conv_nodes if has_dq_input(n))
q_linear = sum(1 for n in linear_nodes if has_dq_input(n))
print(f"\nQuantized ops:")
print(f"  Conv2d:  {q_conv}/{len(conv_nodes)}")
print(f"  Linear:  {q_linear}/{len(linear_nodes)}")
print(f"  Total:   {q_conv + q_linear}/{len(conv_nodes) + len(linear_nodes)}")

float_bytes = sum(p.numel() * 4 for p in model.parameters())

with torch.no_grad():
    float_out = model(*example_inputs)
    quant_out = quantized(*example_inputs)
print(f"\nOutput diff (float32 vs int8):")
for i, label in enumerate(["pos_action", "ori_action", "grip_action"]):
    diff = (float_out[i] - quant_out[i]).abs()
    print(f"  {label}: max={diff.max().item():.6f}, mean={diff.mean().item():.6f}")

compiled_float = torch.compile(model, backend="inductor")
with torch.no_grad():
    compiled_float(*example_inputs)

compiled_quant = torch.compile(quantized, backend="inductor")
with torch.no_grad():
    compiled_quant(*example_inputs)

n_warmup = 20
n_runs = 10
with torch.no_grad():
    for _ in range(n_warmup):
        compiled_float(*example_inputs)
    t0 = time.perf_counter()
    for _ in range(n_runs):
        compiled_float(*example_inputs)
    float_time = (time.perf_counter() - t0) / n_runs

    for _ in range(n_warmup):
        compiled_quant(*example_inputs)
    t0 = time.perf_counter()
    for _ in range(n_runs):
        compiled_quant(*example_inputs)
    quant_time = (time.perf_counter() - t0) / n_runs

print(f"\nLatency ({n_runs} runs ):")
print(f"  Float32: {float_time*1000:.2f} ms")
print(f"  Int8:    {quant_time*1000:.2f} ms")
print(f"  Speedup: {float_time/quant_time:.2f}x")

os.makedirs(SAVE_DIR, exist_ok=True)

sd = quantized.state_dict()
clean_sd = {k: v for k, v in sd.items() if not k.endswith(".weight")}

int8_elements = sum(v.numel() for v in clean_sd.values() if v.dtype == torch.int8)
fp32_elements = sum(v.numel() for v in clean_sd.values() if v.dtype == torch.float32)
int64_elements = sum(v.numel() for v in clean_sd.values() if v.dtype == torch.int64)
print(f"\nState dict:")
print(f"  Int8:    {int8_elements:,}")
print(f"  Float32: {fp32_elements:,} (biases + scales)")
print(f"  Int64:   {int64_elements:,} (zero_points)")

sd_path = os.path.join(SAVE_DIR, "mock_policy_int8.pt")
torch.save(clean_sd, sd_path)
sd_size_kb = os.path.getsize(sd_path) / 1024
print(f"\nFile size:    {sd_size_kb:.1f} KB")
print(f"vs Float32:   {float_bytes / 1024:.1f} KB")
print(f"Compression:  {float_bytes / 1024 / sd_size_kb:.1f}x")

with torch.no_grad():
    original_out = quantized(*example_inputs)

loaded_sd = torch.load(sd_path, weights_only=True)
quantized.load_state_dict(loaded_sd, strict=False)

with torch.no_grad():
    reloaded_out = quantized(*example_inputs)

match = all((original_out[i] == reloaded_out[i]).all() for i in range(3))
print(f"\nReload exact match: {match}")
