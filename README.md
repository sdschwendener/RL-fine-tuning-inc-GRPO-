# GRPO fine-tuning in Rust

Fine-tune a language model with **Group Relative Policy Optimization (GRPO)**.
You supply prompts and either expected answers or a custom scoring program.
The trainer uses those scores to improve the model's responses.

## How it works

1. The model generates several answers to the same prompt.
2. A reward function scores each answer. GRPO compares scores within the group
   to decide which responses to encourage or discourage.
3. The trainer favors higher-scoring responses. Clipping discourages large
   probability changes, and an optional KL penalty limits drift from the
   original model.

The [Rust driver](src/bin/grpo-hf.rs) runs the training loop and computes the
policy gradients. A [Python worker](python/hf_worker.py) uses PyTorch,
Transformers and PEFT to load Hugging Face checkpoints, generate text and
update weights on CPU or CUDA.

## Try GRPO with Rust alone

From the repository root, use Rust 1.85.1 to run a small CPU demo. It needs
no model download or Python installation.

```sh
cargo test --locked
cargo run --locked --release --bin rust-grpo -- lora
```

The demo learns to generate tokens `[1, 2]` after `[0]`. Watch the target
probability rise from about 6% to 99% over 150 steps. Replace `lora` with
`full` to compare training modes.

## Fine-tune a Hugging Face model

**1. Set up the worker.** These commands install the CPU build of PyTorch.
For CUDA, choose a [PyTorch build](https://pytorch.org/get-started/locally/)
that matches your GPU driver and set `"device": "cuda"` in the job.

```sh
python3.12 -m venv .venv
export GRPO_PYTHON="$PWD/.venv/bin/python"
"$GRPO_PYTHON" -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
"$GRPO_PYTHON" -m pip install -r python/requirements.txt
cargo build --locked --release --bin grpo-hf
```

**2. Create `train.jsonl`.** Each line needs an expected `answer` and either
a plain `prompt` or chat `messages` for a model with a chat template.

```json
{"messages":[{"role":"user","content":"What is 2 + 2? Reply with one digit."}],"answer":"4"}
```

**3. Save `job.json`.** Put a compatible SafeTensors checkpoint and tokenizer
in `models/qwen`, or replace the path with a Hub ID such as `Qwen/Qwen3.5-0.8B`.
This one-step job checks the setup. Choose a new output directory for each run.

```json
{
  "model": "models/qwen",
  "dataset": "train.jsonl",
  "output": "out/qwen-adapter",
  "mode": "lora",
  "device": "cpu",
  "enable_thinking": false,
  "group_size": 4,
  "max_new_tokens": 8,
  "steps": 1
}
```

**4. Run training.**

```sh
target/release/grpo-hf train job.json
```

**LoRA** freezes the base model and trains a small adapter. Load the saved PEFT
adapter and tokenizer with the same base model, or set `"merge_lora": true` to
export a standalone model. For **full fine-tuning**, set `"mode": "full"` to
update all weights. This requires more memory.

## Getting useful results

The default reward is an exact match after trimming whitespace. When every answer
earns the same score there is nothing to learn, so the step prints `update skipped`
and leaves the weights unchanged. If this happens often, check the answer format
and use prompts of varied difficulty.

| Goal | Job settings |
| --- | --- |
| Accept several answers | Add `"alternate_answers": ["four"]` to a line in the dataset. |
| Compare numbers or a final line | Add `"verifier": "integer"` to a line so that `+004` matches `4`, or `"final_line"` to score only a last line such as `Final: 4`. Write the answers in the same format. |
| Check math answers | Add `"verifier": "math"`. The final answer is the last `\boxed{}`, the text after `####` or "answer is", or in prose the last number. LaTeX spacing and wrappers are ignored and numbers compare as exact fractions, so `\boxed{0.5}` matches `1/2` and `1,000` matches `1000.0`. Hearth has no equivalent. |
| Score just the final answer | Set `answer_marker` to a delimiter such as `</think>`. A missing marker scores zero. |
| Use custom scoring | Set `reward_program` to a trusted executable. It reads the example and `completions` as JSON on stdin and returns one score per completion as a JSON array. |
| Measure improvement | Set `eval_dataset` to a separate JSONL file to compare held-out rewards before and after training. |
| Find prompts that are too easy or too hard | Set `eval_rewards` to a file for the mean reward of each evaluation prompt. With `"steps": 0`, the engine evaluates without training. |
| Resume training | Set `checkpoint_dir` and `checkpoint_every`. Later, point `resume_from` at a step directory and set `steps` to the desired total. |
| Start from a LoRA adapter | Set `"adapter"` to a PEFT adapter folder trained on `model`, with `"mode": "lora"`. Training continues that adapter, and with `"steps": 0` and an `eval_dataset` the job only evaluates it. |
| Control evaluation sampling | `eval_temperature` (default 1.0; 0 decodes greedily) and `eval_top_p` apply to evaluation only; training always samples at 1.0. `eval_answers` names a JSON-lines file that receives every evaluation answer with its prompt index, reward and verifier key (for majority voting). Set `rollout_batch_size` to sample a prompt's answers in one batch. |
| Combine several prompts per update | Set `prompts_per_step`. Each optimizer step samples that many prompt groups and adds their gradients; a step is skipped only when every group is tied. |
| Shape training rewards | `require_stop: true` gives no reward to answers cut off at `max_new_tokens`. `length_penalty` (0 to 1) takes that share of a rewarded answer's reward at the length limit, in proportion to its length, so shorter correct answers win. Evaluation is not shaped. |
| Distill on policy from a teacher | Set `teacher` to a Hugging Face checkpoint with the student's tokenizer (otherwise the job stops). The student samples answers as in GRPO, and each sampled token's advantage is the teacher's log-probability minus the student's, a sampled estimate of reverse KL; no reward function is needed. Rewards are still computed from the dataset's answers and reported. Each step adds `teacher_kl`. Set `kl_weight` to 0 unless the student should also stay near its start. |

## Compatibility

[Offline tests](tests/) use small, generated checkpoints for Llama, Qwen3.5,
Kimi K2, Phi-3, Gemma 3 text, Mistral and DeepSeek-V3. Published variants and
GPU memory requirements vary. GGUF support is limited to F16 export and
standalone sampling through llama.cpp.
