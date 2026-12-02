# LLM lab: from-scratch transformers to tool-using agents

Hands-on machine-learning work on language models, built to run on a CPU-only machine.

## What is here

| Area | Where | What it does |
|---|---|---|
| Transformer from scratch | `model.py`, `model_jax.py`, `tokenizer.py`, `train.py`, `train_jax.py` | The same GPT-style decoder in PyTorch and JAX/Flax (pre-norm blocks, tied output head) with a shared byte-level BPE tokenizer, so the two implementations can be compared. |
| Retrieval-grounded generation | `rag_sample.py`, `data/*.py` | A small Wikipedia-trained GPT whose generation is seeded with retrieved text. |
| LoRA fine-tuning | `finetune_distill.py`, `finetune_hf.py`, `finetune_whisper.py` | LoRA on Qwen2.5-1.5B (answer-only loss mask, held-out validation, best-by-validation-loss checkpoint) and on Whisper for one speaker's voice. |
| Tool-calling fine-tuning | `tool_calling.py`, `build_tool_data.py`, `finetune_tools.py`, `eval_tools.py` | Trains a small model to call tools and scores it: right tool, schema-valid arguments, correct meaning, sensible follow-up. |
| RL from verifiable rewards | `rlhf/` | GRPO-style fine-tuning with a rule-based reward and a KL penalty. Keeps the best checkpoint by held-out accuracy (early stopping). |
| Classic RL | `rl/` | Tabular Q-learning, DQN and PPO agents in one grid world, with tests. |
| Agents and serving | `agent/`, `api.py`, `chat_completions.py`, `Dockerfile` | A tool-calling agent runtime (including an ERP finance assistant), a FastAPI server and Docker setup. |
| Tests | `tests/`, `rl/tests/` | Unit tests for tool calling, the evaluation harness, the trainer, the agents and the API. |

## Honest notes

* `data/claude_qa.jsonl` was written by Claude (knowledge distillation); no API was called.
* The LoRA run overfits late in training (train loss about 0.13 against validation loss about 1.8). The best checkpoint by validation loss (1.10) is the one used.
* The GRPO run reached 42% held-out accuracy at step 15, then fell as it overfit; the best checkpoint is the one kept.
* Not in this repository: the 51 GB Wikipedia dump and index, model checkpoints, and personal voice recordings.

## Running

```
pip install -r requirements.txt
python -m pytest tests rl/tests
```
