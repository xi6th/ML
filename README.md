# ML

Hands-on machine-learning work on language models and reinforcement learning, built to run on a CPU-only machine. Each folder is self-contained; run its commands from inside that folder.

| Folder | What it is |
|---|---|
| [`transformer-from-scratch/`](transformer-from-scratch) | The same GPT-style decoder in PyTorch (`model.py`) and JAX/Flax (`model_jax.py`) with a shared byte-level BPE tokenizer, so the implementations can be compared. Training scripts, Wikipedia data preparation, and retrieval-grounded generation (`rag_sample.py`). |
| [`lora-finetuning/`](lora-finetuning) | LoRA fine-tuning: Qwen2.5-1.5B on distilled Q&A (answer-only loss mask, held-out validation, best-by-validation-loss checkpoint), distilgpt2, and Whisper for one speaker's voice. |
| [`rlhf-grpo/`](rlhf-grpo) | GRPO-style RL fine-tuning of the small wiki GPT with a rule-based verifier reward and a KL penalty; keeps the best checkpoint by held-out accuracy. Plus an SFT baseline. |
| [`reinforcement-learning/`](reinforcement-learning) | Tabular Q-learning, DQN and PPO agents sharing one grid-world environment, with reward curves and tests. |
| [`llm-agents/`](llm-agents) | Tool calling for a small local model: the shared tool-call format, training-set builder, LoRA trainer, and an evaluation harness. Also the agent runtime (including an ERP finance assistant), a FastAPI server, Docker setup and the test suite. |

## Honest notes

* `lora-finetuning/data/claude_qa.jsonl` was written by Claude (knowledge distillation); no API was called.
* The Qwen LoRA run overfits late in training (train loss about 0.13, validation loss about 1.8). The best checkpoint by validation loss (1.10) is the one used.
* The GRPO run reached 42% held-out accuracy at step 15, then fell as it overfit; the best checkpoint is the one kept.
* Not in this repository: the 51 GB Wikipedia dump and index, model checkpoints, and personal voice recordings.

## Cross-folder dependencies

`rlhf-grpo` imports the model and tokenizer from `transformer-from-scratch` (run its scripts from that folder, for example `python ../rlhf-grpo/grpo_finetune.py`). `lora-finetuning/collect_voice_data.py` imports from `llm-agents`. `llm-agents/build_tool_data.py` reads the Q&A set in `lora-finetuning/data`.

## Tests

```
cd llm-agents && python -m pytest tests
cd reinforcement-learning && python -m pytest tests
```
The API tests need `torch`; the RL tests need `numpy`.
