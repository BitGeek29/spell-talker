# spell-talker

[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-spell--talker--20m--looped-yellow)](https://huggingface.co/BitGeek29/spell-talker-20m-looped)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)

Training and inference pipeline for **spell-talker**, a lightweight 41.8M-parameter language model built from scratch in PyTorch for reasoning and task comprehension.

**Pretrained Weights:** [huggingface.co/BitGeek29/spell-talker-20m-looped](https://huggingface.co/BitGeek29/spell-talker-20m-looped)

---

A compact recurrent-depth (Universal) autoregressive language model built with `LoopedCustomGPT` for multi-step reasoning and task comprehension. Instead of stacking distinct decoder blocks, it unrolls a single weight-tied `TransformerBlock` across recurrent computation steps with input-embedding injection and learned step embeddings—achieving **8 to 32 layers of effective compute depth** with only **~20.3M parameters**.

## Model Architecture & Specs

| Specification | Value | Breakdown / Notes |
| :--- | :--- | :--- |
| **Architecture** | `LoopedCustomGPT` | Recurrent-depth decoder-only Transformer |
| **Total Parameters** | **20,334,080 (~20.3M)** | Less than half the footprint of `spell-talker-42m-dense` |
| **Effective Compute Depth** | **8 layers** (scalable up to 32) | `1` shared `TransformerBlock` unrolled `n_loops=8` times (`max_loops=32`) |
| **Embedding Parameters** | 16,662,528 (81.9%) | `tok_emb` (`16,384,000`) + `pos_emb` (`262,144`) + `step_emb` (`16,384`) |
| **Shared Transformer Block** | 3,146,880 (15.5%) | `1` weight-tied block (`attn`: `1,048,576` + `mlp`: `2,097,152` + `2× RMSNorm`: `1,024`) |
| **Input Injection Layer** | 524,288 (2.6%) | `input_inject` (`Linear(1024, 512)`, concatenates `[x, x_init]` at every step) |
| **Final Norm & LM Head** | 512 | `RMSNorm` (`512`) + weight-tied `lm_head` (`0` unique params) |
| **Attention & FFN** | 8 heads, `d_model=512`, SwiGLU | Causal self-attention with RMSNorm pre-normalization |
| **Context Length** | 512 tokens | Defined by `block_size=512` |
| **Vocabulary Size** | 32,000 | Weight-tied input/output embeddings |
| **Training Strategy** | Truncated BPTT (`bptt_steps=8`) | Runs warmup loops under `torch.no_grad()` before tracking gradients on final 8 loops |
---

## Installation

```bash
git clone https://github.com/BitGeek29/spell-talker.git
cd spell-talker
pip install torch safetensors huggingface_hub

```

---

## Quickstart (Load from Hugging Face)

Download and run the weights directly from [Hugging Face](https://www.google.com/url?sa=E&source=gmail&q=https://huggingface.co/BitGeek29/spell-talker-20m-looped):

```python
import torch
from src.model import CustomGPT

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

model = CustomGPT.from_pretrained("BitGeek29/spell-talker-20m-looped").to(device)
model.eval()

# Example forward pass with dummy token IDs
idx = torch.randint(0, 32000, (1, 16), device=device)
with torch.no_grad():
    logits = model(idx)

print(logits.shape)  # torch.Size([1, 16, 32000])

```

---

## Exporting `.ckpt` Checkpoints to Hugging Face

If you have a local `.ckpt` checkpoint, convert it safely on CPU (handling tied weights automatically via `PyTorchModelHubMixin`) and push it to the Hub:

```python
import torch
from src.model import CustomGPT

model = CustomGPT()
state_dict = torch.load("model.ckpt", map_location="cpu", weights_only=True)
model.load_state_dict(state_dict)

model.push_to_hub("BitGeek29/spell-talker-20m-looped")

```

---

## License

This project is licensed under the Apache 2.0 License. See [LICENSE](https://www.google.com/search?q=LICENSE) for details.