```plaintext
**Subtitle**
Comparing a 42M Dense Transformer, a 117M-A67M Mixture-of-Experts, and a 20M Weight-Tied Looped Model from scratch in pure PyTorch—from a 4 GB RTX 3050 to a free-tier Colab Tesla T4.

**5 SEO Tags**

* `machinelearning` (Medium: `Machine Learning`)
* `deeplearning` (Medium: `Deep Learning`)
* `pytorch` (Medium: `PyTorch`)
* `llm` (Medium: `Large Language Models`)
* `ai` (Medium: `Artificial Intelligence`)

**Cover Image Prompt**

> Minimalist technical editorial illustration on a warm matte off-white paper background (`#F7F3EB`) with crisp dark charcoal (`#2B2620`) thick-line architectural diagrams, comparing three compact neural network topologies side-by-side: a solid 8-layer dense stack labeled "42M DENSE", a branching multi-path routing network with glowing amber highlights labeled "117M-A67M MoE", and a recursive circular loop block labeled "20M LOOPED", clean geometric flat vector aesthetic, high contrast, subtle tactile paper grain, wide 16:9 composition, no clutter, no photorealistic faces.
```

![Thumbnail](thumbnail1.png)

# I Built Three LLM Architectures From Scratch on a 4 GB Laptop GPU—Here’s What Happened

Most discussions around language model architectures happen at the scale of tens or hundreds of billions of parameters, locked behind multi-node clusters and heavy training abstractions. I wanted to strip all of that away and ask a simpler engineering question: **if you hold the core Transformer backbone fixed, how do Dense, Sparse Mixture-of-Experts (MoE), and Looped Recurrent architectures actually compare when trained from scratch on modest hardware?**

To test this, I built **Spell-Talker** (`BitGeek29/spell-talker`), an open-source training and inference pipeline written in pure PyTorch without high-level training wrappers. Every model was pretrained from scratch on the **TinyStories** dataset (`roneneldan/TinyStories`) using a single consumer GPU (an NVIDIA RTX 3050 with 4 GB VRAM) and validated for free-tier **Google Colab Tesla T4 (16 GB VRAM)** execution.

---

## Controlling the Variables: One Shared Backbone

To make the architectural comparison fair, all three models share the exact same modern LLM primitives:

* **Context Window:** 512 tokens (`block_size = 512`)
* **Hidden Dimension:** 512 (`d_model = 512`) across 8 causal attention heads (`head_dim = 64`)
* **Normalization & Activations:** Pre-norm **RMSNorm** ($\epsilon = 10^{-6}$) paired with bias-free **SwiGLU** feed-forward layers ($4\times$ expansion)
* **Vocabulary:** 32,000 tokens with weight-tied input and output embeddings

By keeping the embeddings, attention geometry, and dataset identical, any difference in loss convergence, throughput, or reasoning behavior comes directly from how each architecture allocates parameters and compute depth.

---

## The Three Architectures Under the Hood

### 1. Spell-Talker 42M Dense (`CustomGPT`)

The baseline model is a standard 8-layer decoder-only causal Transformer. Every token passes through all eight distinct attention and SwiGLU blocks uniformly.

| Specification | Value |
| --- | --- |
| **Architecture** | `CustomGPT` (Decoder-only Causal Transformer) |
| **Total Parameters** | ~41.8M (41,800,000) |
| **Active Parameters / Token** | ~41.8M (41,800,000) |
| **Layers** | 8 distinct Transformer blocks |
| **Attention Heads** | 8 (`head_dim = 64`, causal SDPA) |
| **Hidden Size (`d_model`)** | 512 |
| **Feedforward Network** | Dense SwiGLU ($4\times$ expansion, bias-free) |
| **Context Length** | 512 tokens |
| **Vocabulary Size** | 32,000 |
| **Normalization & Embeddings** | `RMSNorm`, Weight-tied input/output embeddings |
| **Forward Output Signature** | `logits` (or `(logits, loss)` with targets) |

Roughly two-thirds of a Transformer block's parameters live in its feed-forward MLP, while one-third sits in self-attention. In `CustomGPT`, 100% of those parameters engage on every single token, giving a predictable compute-per-token baseline.

---

### 2. Spell-Talker 117M-A67M MoE (`CustomMoEGPT`)

Instead of making the network deeper or wider uniformly, `CustomMoEGPT` replaces each layer's single feed-forward block with **4 independent SwiGLU experts**. This nearly triples total parameter count to **117.3M**, while a Top-2 router ensures only half of the experts execute for any given token—keeping active compute at **67.0M parameters per token**.

| Specification | Value |
| --- | --- |
| **Architecture** | `CustomMoEGPT` (Decoder-only Transformer with Sparse MoE) |
| **Total Parameters** | ~117.3M (117,300,000) |
| **Active Parameters / Token** | ~67.0M (67,000,000) |
| **Layers** | 8 |
| **Attention Heads** | 8 (`head_dim = 64`, causal SDPA) |
| **Hidden Size (`d_model`)** | 512 |
| **Context Length** | 512 tokens |
| **Vocabulary Size** | 32,000 |
| **Experts per Layer** | 4 SwiGLU experts (Top-2 routing) |
| **Normalization & Embeddings** | `RMSNorm`, Weight-tied input/output embeddings |
| **Forward Output Signature** | `(logits, total_aux_loss)` |

**Preventing Router Collapse:** Sparse MoE models fail quickly if the gating network routes every token to the same popular expert. To enforce balanced utilization, `CustomMoEGPT` computes a Switch/ST-MoE auxiliary load-balancing loss across each layer: multiplying every expert's mean gate probability by the fraction of tokens actually dispatched to it, scaled by the number of experts. When one expert hogs the batch, the penalty spikes; when tokens distribute evenly, the loss drops.

---

### 3. Spell-Talker 20M Looped (`LoopedCustomGPT`)

The smallest model takes the exact opposite trade-off: instead of expanding parameter count, it compresses the entire network down to **20.3M parameters** by sharing **one single weight-tied Transformer block** (`blocks_per_loop = 1`) and executing it recurrently.

| Specification | Value |
| --- | --- |
| **Architecture** | `LoopedCustomGPT` (Weight-tied Recurrent-Depth Transformer) |
| **Total Parameters** | 20,334,080 (~20.3M) |
| **Active Parameters / Token** | ~20.3M per loop pass (scales with unrolled loop count) |
| **Effective Depth** | 8 layers default (adjustable 1 to 32 loops at inference) |
| **Shared Transformer Blocks** | 1 (`blocks_per_loop = 1`) |
| **Attention Heads** | 8 (`head_dim = 64`, causal SDPA) |
| **Hidden Size (`d_model`)** | 512 |
| **Feedforward Network** | SwiGLU ($4\times$ expansion, bias-free) |
| **Recurrent Injection** | Concatenated `[x, x_init]` linear projection + learned `step_emb` |
| **Context Length** | 512 tokens |
| **Vocabulary Size** | 32,000 |
| **Training Objective** | Truncated BPTT (`bptt_steps = 8`) with randomized loop counts |

**Why It Doesn't Lose Track of the Input:** Naive weight-tying often suffers from state drift after several iterations. `LoopedCustomGPT` solves this with two mechanisms:

1. **Recurrent Input Injection:** At every iteration, the current hidden representation is concatenated with the original token embedding (`[x, x_init]`) and projected back to 512 dimensions, anchoring every loop pass to the raw input.
2. **Step Embeddings & Randomized Unrolling:** A learned `step_emb` tells the shared block which iteration it is currently executing. Because the model is trained using Truncated Backpropagation Through Time (`bptt_steps = 8`) with randomized loop counts, you can dial its inference depth anywhere from **1 step** (fast drafts) up to **32 steps** (extra test-time compute) without adding a single weight.

*(Note: Training logs for the initial 20M Looped checkpoint were corrupted during export, so full metric curves will be updated in a future retraining pass.)*

---

## Training on a Free-Tier Google Colab Tesla T4

One of the main goals of Spell-Talker is accessibility—none of these checkpoints even cross 1 GB of VRAM during inference, and all three can be trained on a free **Google Colab Tesla T4 (16 GB VRAM)**.

Moving from a 4 GB consumer card to a 16 GB Tesla T4 changes a few practical dynamics:

* **Use FP16 Mixed Precision, Not BF16:** The Tesla T4 runs on NVIDIA's Turing architecture (Compute Capability 7.5), which includes hardware Tensor Cores for **FP16** (`float16`) but lacks native hardware acceleration for `bfloat16`. Running mixed precision in FP16 with gradient scaling keeps matrix multiplications fast and avoids slow software fallbacks.
* **4× VRAM Breathing Room for Unrolled Graphs:** While `LoopedCustomGPT` has the smallest parameter file (~20.3M weights), unrolling 8+ recurrent steps during training retains intermediate activations for every iteration in memory. On a 4 GB card, batch sizes have to stay tightly constrained; on a 16 GB T4, you can scale micro-batches up and cut gradient accumulation steps substantially.
* **MoE Memory vs. Routing Overhead:** Even the 117.3M-parameter MoE model occupies less than 500 MB in raw FP32 weights, leaving plenty of room for optimizer states and activations on a T4, though token-level Top-2 masking introduces slightly more indexing overhead than dense matrix multiplies.

---

## Try the Checkpoints and Verify the Benchmarks Yourself

All three pretrained checkpoints (`spell-talker-42m-dense`, `spell-talker-117m-a67m-moe`, and `spell-talker-20m-looped`) are open-source under the **Apache 2.0** license on Hugging Face under `BitGeek29`, alongside the full PyTorch training notebooks and a zero-dependency browser comparison tool (`M Race · Compare models.html`) in the GitHub repository so you can inspect side-by-side outputs locally.

![Benchmarks GIF](/benchmarks.gif)

End Board — references

Github Repo: https://github.com/BitGeek29/spell-talker
Huggingface: https://huggingface.co/BitGeek29/models
Reddit: https://www.reddit.com/r/deeplearning/comments/1y948j5/built_3_llm_architectures_from_scratch_in_pure