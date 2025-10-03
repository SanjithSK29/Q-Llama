# Q-Llama

Q-Llama is a compact, domain-specialized language model intended to serve as an interactive "Quantum Tutor". It is fine-tuned from the TinyLlama 1.1B chat model using QLoRA to fit consumer-grade GPUs while improving performance on foundational quantum computing topics.

- Purpose: Lower the barrier to learning quantum computing through clear, conversational explanations.
- Scope: Fundamentals, quantum gates, simple algorithms, essential math, and basic coding examples.
- Dataset: ~500 curated/synthetic conversation pairs focused on introductory quantum computing concepts (`SanjithSK29/quantum_dataset`).

## Features
- 4-bit quantized loading with BitsAndBytes (nf4) for memory efficiency
- Parameter-efficient fine-tuning via LoRA adapters
- Reproducible training using Hugging Face `transformers`, `trl`, and `peft`
- Benchmarking using ROUGE metrics against the base model

## Repository Contents
- `Q_Llama.ipynb`: End-to-end notebook for environment setup, dataset use, fine-tuning, and evaluation.
- `README.md`: This document.

## Environment Setup
The notebook includes a one-cell setup that:
- Installs required dependencies: `transformers`, `datasets`, `evaluate`, `peft`, `bitsandbytes`, `accelerate`, `trl`, `nltk`, `rouge-score`, `sacrebleu`, `huggingface_hub`.
- Logs into Hugging Face (required to download/upload models when needed).
- Verifies installations and GPU availability via `nvidia-smi`.

If running outside the notebook, install the core dependencies:
```bash
pip install transformers datasets evaluate peft bitsandbytes accelerate trl nltk rouge-score sacrebleu huggingface_hub
```

## Dataset
The project uses a curated dataset hosted on the Hugging Face Hub:
- Hub repo: `SanjithSK29/quantum_dataset`
- Schema: conversational format with `messages: [{role, content}, ...]`
- Example usage:
```python
from datasets import load_dataset
full_dataset = load_dataset("SanjithSK29/quantum_dataset")
split_dataset = full_dataset["train"].train_test_split(test_size=0.2, seed=42)
train_data = split_dataset["train"]
test_data = split_dataset["test"]
```

## Fine-Tuning (QLoRA on TinyLlama-1.1B-Chat)
Key configuration used in the notebook:
- Base model: `TinyLlama/TinyLlama-1.1B-Chat-v1.0`
- Quantization: 4-bit nf4 with compute dtype `float16`
- LoRA target modules: `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`
- Training args (not exhaustive): batch size 4, gradient accumulation 4, cosine LR schedule, 30 epochs, `fp16=True`
- Output adapters: saved to `tinyllama-1.1B-quantum-chat`

Minimal sketch:
```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer

model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
dataset_name = "SanjithSK29/quantum_dataset"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)
model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb_config, device_map="auto")
model.config.use_cache = False

lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, lora_config)

dataset = load_dataset(dataset_name, split="train")

training_arguments = TrainingArguments(
    output_dir="./results",
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    optim="paged_adamw_32bit",
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    save_steps=50,
    logging_steps=10,
    num_train_epochs=30,
    max_steps=-1,
    fp16=True,
)

trainer = SFTTrainer(model=model, train_dataset=dataset, peft_config=lora_config, args=training_arguments)
trainer.train()
trainer.save_model("tinyllama-1.1B-quantum-chat")
```

## Evaluation
The notebook evaluates 30 test samples using ROUGE via `evaluate`:
- Base vs Fine-Tuned model comparison
- Example results (from the notebook run):
  - Base ROUGE-1/2/L: ~0.354 / 0.110 / 0.224
  - Fine-tuned ROUGE-1/2/L: ~0.384 / 0.122 / 0.237

It also provides qualitative, side-by-side comparisons and a simple bar chart for visualization.

## Inference with Adapters
To run the fine-tuned model for inference:
```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

base_model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
adapter_path = "tinyllama-1.1B-quantum-chat"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)
model = AutoModelForCausalLM.from_pretrained(base_model_id, quantization_config=bnb_config, device_map="auto")
tokenizer = AutoTokenizer.from_pretrained(base_model_id)

model = PeftModel.from_pretrained(model, adapter_path).merge_and_unload()

prompt = "Explain the No-Cloning Theorem and its implications."
inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
outputs = model.generate(**inputs, max_new_tokens=256, temperature=0.2)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

## Security Note
The notebook initially contained a direct `login("<token>")` call. Avoid hard-coding access tokens. Prefer environment variables or interactive login:
```python
from huggingface_hub import login
# login()  # interactive
# or
# import os; login(os.environ["HF_TOKEN"]) 
```
Revoke any inadvertently exposed tokens and recreate them if necessary.

## References
- Hugging Face PEFT: https://huggingface.co/docs/peft/index
- LoRA paper (arXiv): https://arxiv.org/abs/2106.09685
- PEFT conceptual guides: https://huggingface.co/docs/peft/en/conceptual_guides/peft
- Evaluate library: https://huggingface.co/docs/evaluate/index
