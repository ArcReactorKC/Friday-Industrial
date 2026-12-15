import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained(
    "base", dtype=torch.bfloat16, device_map={"": "cpu"}
)
model = PeftModel.from_pretrained(
    base, "adapters/friday-industrial-v0.1", device_map={"": "cpu"}
).merge_and_unload(safe_merge=True)
model.save_pretrained("results/merged")
AutoTokenizer.from_pretrained("base").save_pretrained("results/merged")
