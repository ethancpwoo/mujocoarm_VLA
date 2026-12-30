"""Run the official OpenVLA checkpoint with a configurable CUDA memory budget."""

import ctypes
import json
import subprocess
from pathlib import Path

import torch
from accelerate import cpu_offload, init_empty_weights
from accelerate.utils import set_module_tensor_to_device
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from torch import nn
from transformers import AutoConfig, AutoModelForVision2Seq, AutoProcessor

# The PyTorch 2.1 cu121 wheel bundles CUDA but omits dynamic cuSPARSE.
# Load the matching pip libraries before bitsandbytes probes its CUDA backend.
for library in ("nvjitlink/lib/libnvJitLink.so.12", "cusparse/lib/libcusparse.so.12"):
    path = Path(torch.__file__).parent.parent / "nvidia" / library
    if path.is_file():
        ctypes.CDLL(str(path))

import bitsandbytes as bnb

REVISION = "47a0ec7fc4ec123775a391911046cf33cf9ed83f"
MIB = 1024 ** 2
DEVICE = torch.device("cuda:0")


class NF4Linear(nn.Module):
    """Quantize once. Stream the packed weights of overflow layers from RAM."""

    def __init__(self, linear, resident):
        super().__init__()
        assert linear.bias is None
        packed, self.state = bnb.functional.quantize_4bit(
            linear.weight.to(DEVICE), quant_type="nf4", compress_statistics=True
        )
        self.register_buffer("packed", packed if resident else packed.cpu())

    def forward(self, x):
        return bnb.matmul_4bit(x, self.packed.to(x.device, non_blocking=True).t(), quant_state=self.state)


def checkpoint_path(directory):
    if directory:
        return Path(directory)
    local = Path(".models/openvla-7b")
    if len(list(local.glob("model-*.safetensors"))) == 3:
        return local
    return Path(snapshot_download("openvla/openvla-7b", revision=REVISION,
                                  allow_patterns=["*.json", "*.py", "*.model", "*.safetensors"]))


def build_model(path):
    config = AutoConfig.from_pretrained(path, trust_remote_code=True)
    with init_empty_weights():
        return AutoModelForVision2Seq.from_config(
            config, trust_remote_code=True, torch_dtype=torch.bfloat16,
            attn_implementation="sdpa"
        )


@torch.no_grad()
def place_model(model, budget):
    # The embeddings, output head, projector and quantization scales stay on CUDA.
    # Allow room for the KV cache, temporary dequantization and CUDA workspaces.
    layers = model.language_model.model.layers
    resident = min(len(layers), max(0, (budget - 1152) // 100))
    for index, layer in enumerate(layers):
        for name, module in list(layer.named_modules()):
            if isinstance(module, nn.Linear):
                parent, attr = name.rsplit(".", 1)
                setattr(layer.get_submodule(parent), attr, NF4Linear(module, index < resident))
    for module in model.language_model.modules():
        if not isinstance(module, NF4Linear) and not list(module.children()):
            module.to(DEVICE)
    model.projector.to(DEVICE)
    # Both vision encoders run once per action. Keep their original BF16 weights.
    if budget >= 6000:
        model.vision_backbone.to(DEVICE)
    else:
        for encoder in model.vision_backbone.children():
            for name, _ in list(encoder.named_parameters()):
                if not name.startswith("blocks."):
                    set_module_tensor_to_device(encoder, name, DEVICE)
            cpu_offload(encoder.blocks, execution_device=DEVICE, preload_module_classes=["Block"])
    print(f"CUDA-resident decoder layers: {resident}/{len(layers)}. "
          f"All layers compute on {torch.cuda.get_device_name(0)}.", flush=True)
    return model.eval()


def load_policy(directory=None, gpu_mib=None):
    if not torch.cuda.is_available():
        raise RuntimeError("OpenVLA requires a CUDA GPU in this setup")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    path = checkpoint_path(directory)
    processor = AutoProcessor.from_pretrained(path, trust_remote_code=True)
    model = build_model(path)
    index = json.loads((path / "model.safetensors.index.json").read_text())
    # Memory-map instead of allocating a second 15 GB copy in system RAM.
    weights = {}
    for shard in sorted(set(index["weight_map"].values())):
        weights.update(load_file(path / shard, device="cpu"))
    model.load_state_dict(weights, assign=True, strict=True)
    del weights
    # In WSL, CUDA alone can overlook VRAM in use by Windows applications.
    free = torch.cuda.mem_get_info()[0] // MIB
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "-i", "0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True, timeout=10
        )
        free = min(free, int(output.strip()))
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    budget = min(gpu_mib or free, free - 512)
    if budget < 1400:
        raise RuntimeError(f"Only {free} MiB of GPU memory free. Close other GPU apps and retry.")
    print(f"Free GPU memory: {free} MiB. Target: {budget} MiB.", flush=True)
    return processor, place_model(model, budget)


@torch.inference_mode()
def predict(policy, image, command):
    processor, model = policy
    prompt = f"In: What action should the robot take to {command}?\nOut:"
    inputs = processor(prompt, image).to(DEVICE, dtype=torch.bfloat16)
    # OpenVLA appends an extra token internally. Let generate build its mask
    # after that insertion for this single, unpadded example.
    inputs.pop("attention_mask", None)
    return model.predict_action(**inputs, unnorm_key="bridge_orig", do_sample=False)
