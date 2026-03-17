import sys
import time
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/mazzalore/PycharmProjects/Surg-IL/src")
import os

os.environ["VERSATIL_CACHE_DIR"] = "/tmp/versatil_cache"

import torch
import torch.nn as nn
from omegaconf import OmegaConf
from hydra.utils import instantiate
from torch.export import export

from torchao.quantization.pt2e.quantize_pt2e import prepare_pt2e, convert_pt2e
from torchao.quantization.pt2e.quantizer.x86_inductor_quantizer import (
    X86InductorQuantizer,
    get_default_x86_inductor_quantization_config,
)
from versatil.data.tokenization.tokenizer import Tokenizer

SAVE_DIR = "/home/mazzalore/PycharmProjects/vanilla_quantization/quantized_models"
CKPT_DIR = "/mnt/cluster/workspaces/mazzalore/libero/end_to_end_training_runs/libero_lerobot/action_transformer_language_tiny/20260217_115007"


def load_policy():
    cfg = OmegaConf.load(f"{CKPT_DIR}/config.yaml")
    OmegaConf.update(cfg, "policy.device", "cpu")
    OmegaConf.update(cfg, "policy.decoder.device", "cpu")
    policy = instantiate(cfg.policy, _recursive_=True)
    ckpt = torch.load(f"{CKPT_DIR}/best-53-0.8167.ckpt", map_location="cpu", weights_only=False)
    clean_sd = {k.replace("policy.", "", 1): v for k, v in ckpt["state_dict"].items() if k.startswith("policy.")}
    policy.load_state_dict(clean_sd)
    _orig_load = torch.load
    torch.load = lambda *a, **kw: _orig_load(*a, **{**kw, "weights_only": False})
    tokenizer = Tokenizer.from_pretrained(f"{CKPT_DIR}/tokenizer", device=torch.device("cpu"))
    torch.load = _orig_load
    policy.set_tokenizer(tokenizer)
    policy.eval()
    return policy, tokenizer


class ExportablePolicy(nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.encoding_pipeline = policy.encoding_pipeline
        self.decoder = policy.decoder
        self.algorithm = policy.algorithm

    def forward(self, agentview_rgb, eye_in_hand_rgb, tokenized_observations, is_pad_observation):
        obs_dict = {
            "agentview_rgb": agentview_rgb,
            "eye_in_hand_rgb": eye_in_hand_rgb,
            "tokenized_observations": tokenized_observations,
            "is_pad_observation": is_pad_observation,
        }
        features = self.encoding_pipeline(obs_dict)
        predictions = self.decoder(features)
        return predictions["ee_pos_action"], predictions["ee_ori_action"], predictions["gripper_state_action"]


policy, tokenizer = load_policy()
print(f"Loaded policy: {sum(p.numel() for p in policy.parameters()):,} params")
print(f"Linear layers: {sum(1 for _, m in policy.named_modules() if isinstance(m, nn.Linear))}")
print(f"Conv2d layers: {sum(1 for _, m in policy.named_modules() if isinstance(m, nn.Conv2d))}")

exportable = ExportablePolicy(policy)
agentview = torch.randn(1, 1, 3, 256, 256)
eye_in_hand = torch.randn(1, 1, 3, 256, 256)
tokenized = tokenizer.observation_tokenizer.tokenize({"language_instruction": ["pick up the red cup"]})
token_ids = tokenized["tokenized_observations"]
is_pad = tokenized["is_pad_observation"]
example_inputs = (agentview, eye_in_hand, token_ids, is_pad)


exported_model = export(exportable, example_inputs, strict=False).module()
quantizer = X86InductorQuantizer()
quantizer.set_global(get_default_x86_inductor_quantization_config())
prepared = prepare_pt2e(exported_model, quantizer)

with torch.no_grad():
    for _ in range(100):
        calib = tuple(torch.randn_like(t) if t.is_floating_point() else t for t in example_inputs)
        prepared(*calib)

quantized = convert_pt2e(prepared)

print(f"\n{'─'*60}")
print("QUANTIZATION REPORT")
print(f"{'─'*60}")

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

float_bytes = sum(p.numel() * 4 for p in exported_model.parameters())
int8_weight_bytes = 0
remaining_fp32_bytes = 0
for node in quantized.graph.nodes:
    if node.op != "call_function" or "conv2d" not in str(node.target) and "linear" not in str(node.target):
        continue
    if not has_dq_input(node):
        continue
    weight_arg = node.args[1]
    if hasattr(weight_arg, "target") and "dequantize" in str(weight_arg.target):
        dq_node = weight_arg
        q_node = dq_node.args[0]
        if hasattr(q_node, "target") and "quantize" in str(q_node.target):
            weight_node = q_node.args[0]
            if weight_node.op == "get_attr":
                param = getattr(quantized, weight_node.target.replace(".", "_"), None)
                if param is None:
                    parts = weight_node.target.split(".")
                    obj = quantized
                    for part in parts:
                        obj = getattr(obj, part)
                    param = obj
                if param is not None:
                    int8_weight_bytes += param.numel() * 1
int8_total = int8_weight_bytes + (float_bytes - int8_weight_bytes * 4)
print(f"\nModel size (after inductor compilation):")
print(f"  Float32 original:  {float_bytes / 1024 / 1024:.2f} MB")
print(f"  Int8 runtime:      {int8_total / 1024 / 1024:.2f} MB")
print(f"  Compression:       {float_bytes / int8_total:.1f}x")

with torch.no_grad():
    float_out = exported_model(*example_inputs)
    quant_out = quantized(*example_inputs)
print(f"\nOutput comparison (float32 vs int8):")
for i, label in enumerate(["ee_pos_action", "ee_ori_action", "gripper_state_action"]):
    diff = (float_out[i] - quant_out[i]).abs()
    print(f"  {label}: max_diff={diff.max().item():.6f}, mean_diff={diff.mean().item():.6f}")
print(f"  Output shapes: {[o.shape for o in quant_out]}")

print(f"\n{'─'*60}")
print("COMPILATION & BENCHMARK")
print(f"{'─'*60}")

print("Compiling float32 model...")
compiled_float = torch.compile(exported_model, backend="inductor")
with torch.no_grad():
    compiled_float(*example_inputs)

print("Compiling int8 model...")
compiled_quant = torch.compile(quantized, backend="inductor")
with torch.no_grad():
    compiled_quant(*example_inputs)

n_warmup = 20
n_runs = 100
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

print(f"\nLatency ({n_runs} runs, batch_size=1):")
print(f"  Float32 compiled: {float_time*1000:.2f} ms")
print(f"  Int8 compiled:    {quant_time*1000:.2f} ms")
print(f"  Speedup:          {float_time/quant_time:.2f}x")

print(f"\n{'─'*60}")
print("SAVE")
print(f"{'─'*60}")

os.makedirs(SAVE_DIR, exist_ok=True)

sd = quantized.state_dict()
clean_sd = {k: v for k, v in sd.items() if not k.endswith(".weight")}

int8_elements = sum(v.numel() for v in clean_sd.values() if v.dtype == torch.int8)
fp32_elements = sum(v.numel() for v in clean_sd.values() if v.dtype == torch.float32)
int64_elements = sum(v.numel() for v in clean_sd.values() if v.dtype == torch.int64)
print(f"\n  State dict (stripped redundant float32 weights):")
print(f"    Int8 elements:    {int8_elements:,}")
print(f"    Float32 elements: {fp32_elements:,} (biases + scales)")
print(f"    Int64 elements:   {int64_elements:,} (zero_points)")

sd_path = os.path.join(SAVE_DIR, "quantized_policy_int8.pt")
torch.save(clean_sd, sd_path)
sd_size_mb = os.path.getsize(sd_path) / 1024 / 1024
print(f"\n  Saved: {sd_path}")
print(f"  File size:     {sd_size_mb:.2f} MB")
print(f"  vs Float32:    {float_bytes / 1024 / 1024:.2f} MB")
print(f"  Compression:   {float_bytes / 1024 / 1024 / sd_size_mb:.1f}x")

print(f"\n{'─'*60}")
print("RELOAD & VERIFY")
print(f"{'─'*60}")

with torch.no_grad():
    original_out = quantized(*example_inputs)

loaded_sd = torch.load(sd_path, weights_only=True)
quantized.load_state_dict(loaded_sd, strict=False)

with torch.no_grad():
    reloaded_out = quantized(*example_inputs)

print(f"\n  Output comparison (before save vs after reload):")
for i, label in enumerate(["ee_pos_action", "ee_ori_action", "gripper_state_action"]):
    diff = (original_out[i] - reloaded_out[i]).abs()
    print(f"    {label}: max_diff={diff.max().item():.10f}")
match = all((original_out[i] == reloaded_out[i]).all() for i in range(3))
print(f"  Exact match: {match}")