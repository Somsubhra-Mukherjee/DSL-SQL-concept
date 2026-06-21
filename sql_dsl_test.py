import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE_MODEL = "HuggingFaceTB/SmolLM2-135M"
ADAPTER_PATH = "./smollm_dsl_to_sql_lora"

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
tokenizer.pad_token = tokenizer.eos_token

device = "mps"

model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.float16
).to(device)

model = PeftModel.from_pretrained(
    model,
    ADAPTER_PATH
)

model.eval()

def build_prompt(dsl: dict) -> str:
    dsl_text = json.dumps(dsl, indent=2)
    return f"""
DSL:
{dsl_text}

SQL:
"""

def run_sql_dsl_test(dsl: dict, max_new_tokens: int = 64) -> str:
    prompt = build_prompt(dsl)
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=0
        )
    return tokenizer.decode(output[0], skip_special_tokens=True).strip()

if __name__ == "__main__":
    sample_dsl = {
        "operation": "retrieve",
        "output_fields": ["COUNT(*)"],
        "target_tables": ["employee"],
        "constraints": {
            "field": "salary",
            "comparison": "greater_than",
            "value": 50000
        }
    }
    print(run_sql_dsl_test(sample_dsl))