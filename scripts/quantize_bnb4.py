"""Export a self-contained bitsandbytes NF4 checkpoint of GigaChat4."""
import argparse
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

p = argparse.ArgumentParser()
p.add_argument("source", type=Path)
p.add_argument("output", type=Path)
args = p.parse_args()

spec = importlib.util.spec_from_file_location(
    "configuration_gigachat4", args.source / "configuration_gigachat4.py"
)
if spec is None or spec.loader is None:
    raise SystemExit(f"cannot import configuration from {args.source}")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
sys.modules.setdefault("configuration_gigachat4", module)
AutoConfig.register(module.GigaChat4Config.model_type, module.GigaChat4Config, exist_ok=True)

quantization = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    llm_int8_skip_modules=["gate_up_projection", "gate_down_projection"],
)
model = AutoModelForCausalLM.from_pretrained(
    args.source,
    dtype=torch.bfloat16,
    quantization_config=quantization,
    device_map="auto",
    trust_remote_code=True,
)
model.save_pretrained(args.output, safe_serialization=True, max_shard_size="5GB")
tokenizer = AutoTokenizer.from_pretrained(args.source, trust_remote_code=True)
tokenizer.save_pretrained(args.output)
for name in ("configuration_gigachat4.py", "modeling_gigachat4.py"):
    shutil.copy2(args.source / name, args.output / name)

config = json.loads((args.output / "config.json").read_text())
assert config["quantization_config"]["load_in_4bit"]
assert config["quantization_config"]["bnb_4bit_quant_type"] == "nf4"
assert config["quantization_config"]["bnb_4bit_use_double_quant"]
print(f"Saved NF4 checkpoint to {args.output}")
