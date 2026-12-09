# spell-talker
Training and inference pipeline for spell-talker, a lightweight language model for reasoning and task comprehension

Topics (Tags):llm, reasoning, reasoning-models, pytorch, small-language-models, chain-of-thought, safetensors, task-comprehension

## Discussion

> 💡 **Join the discussion!** Share your thoughts, ask questions, or see what others are saying about these implementations over on [![Reddit Discussion](https://img.shields.io/badge/Reddit-Discussion-FF4500.svg?logo=reddit&logoColor=white)](https://www.reddit.com/r/deeplearning/comments/1y948j5/built_3_llm_architectures_from_scratch_in_pure/) 
[![Reddit](https://img.shields.io/badge/Reddit-r%2Fdeeplearning-555555.svg?labelColor=FF4500)](https://www.reddit.com/r/deeplearning/comments/1y948j5/built_3_llm_architectures_from_scratch_in_pure/) 
[![Reddit](https://img.shields.io/badge/Reddit-r%2Fmachinelearningnews-555555.svg?labelColor=FF4500)](https://www.reddit.com/r/machinelearningnews/comments/1y94b0s/open_source_spelltalker_fromscratch_pytorch) 

[www.reddit.com/r/deeplearning/comments/1y948j5/built_3_llm_architectures_from_scratch_in_pure](https://www.reddit.com/r/deeplearning/comments/1y948j5/built_3_llm_architectures_from_scratch_in_pure). [www.reddit.com/r/machinelearningnews/comments/1y94b0s/open_source_spelltalker_fromscratch_pytorch](https://www.reddit.com/r/machinelearningnews/comments/1y94b0s/open_source_spelltalker_fromscratch_pytorch).

## Blog

> 📖 **Read the full write-up!** Dive into the architecture breakdowns, training benchmarks, and lessons learned on Medium:
>
> [![Medium - Read the Article](https://img.shields.io/badge/Medium-Read_the_Article-12100E.svg?logo=medium&logoColor=white)](https://medium.com/@shaikhhaseeb301/i-built-three-llm-architectures-from-scratch-on-a-4-gb-laptop-gpu-heres-what-happened-70fd5e688253)
> [![DEV - Read the Article](https://img.shields.io/badge/DEV-Read_the_Article-0A0A0A.svg?logo=devdotto&logoColor=white)](https://dev.to/bitgeek29/i-built-three-llm-architectures-from-scratch-on-a-4-gb-laptop-gpu-heres-what-happened-2g46)

- **Medium:** [https://medium.com/@shaikhhaseeb301/i-built-three-llm-architectures-from-scratch-on-a-4-gb-laptop-gpu-heres-what-happened-70fd5e688253](https://medium.com/@shaikhhaseeb301/i-built-three-llm-architectures-from-scratch-on-a-4-gb-laptop-gpu-heres-what-happened-70fd5e688253)
- **DEV Community:** [https://dev.to/bitgeek29/i-built-three-llm-architectures-from-scratch-on-a-4-gb-laptop-gpu-heres-what-happened-2g46](https://dev.to/bitgeek29/i-built-three-llm-architectures-from-scratch-on-a-4-gb-laptop-gpu-heres-what-happened-2g46)

## Model Benchmarking

![Benchmarks GIF](benchmarks.gif)

**Want to verify the results yourself?**

You can independently reproduce and verify the benchmarks:

1. Download `results_dense_vs_moe.json`.
2. Open `M Race · Compare models.html` in your browser.
3. Load the downloaded JSON results.
4. Run all tests to compare the models and verify the benchmark results.

Explore the results yourself and see how Dense and MoE models compare!

## Model Charts

### [Spell-Talker 42M (Dense)](spell-talker-42m-dense-model/README.md)
[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-spell--talker--42m--dense-yellow)](https://huggingface.co/BitGeek29/spell-talker-42m-dense)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)

![42M Dense Model Chart](spell-talker-42m-dense-model/chart_dense_model.png)

### [Spell-Talker 117M-A67M (MoE)](spell-talker-117m-a67m-moe-model/README.md)
[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-spell--talker--117m--a67m--moe-yellow)](https://huggingface.co/BitGeek29/spell-talker-117m-a67m-moe)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)

![117M MoE Model Chart](spell-talker-117m-a67m-moe-model/chart_moe_model.png)

### [Spell-Talker 20M (Looped)](spell-talker-20m-looped-model/README.md)
[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-spell--talker--20m--looped-yellow)](https://huggingface.co/BitGeek29/spell-talker-20m-looped)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
> **Note:** Training logs were corrupted, so the complete metrics couldn't be recovered. I plan to retrain and update the logs in the future, though I'm currently tied up with other projects.

![20M Looped Model Chart](spell-talker-20m-looped-model/chart_looped_model.png)


