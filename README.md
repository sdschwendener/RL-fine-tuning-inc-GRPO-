# GRPO fine-tuning in Rust

This is a CPU reference implementation of Group Relative Policy Optimization
(GRPO). It supports full-weight fine-tuning and LoRA on a small causal recurrent
language model. The reference model uses integer token IDs and runs entirely in Rust.

## Run the demo

From the repository root with Rust 1.85.1 installed:

```sh
cargo test --locked
cargo run --locked --release --bin rust-grpo -- full
cargo run --locked --release --bin rust-grpo -- lora
```

The demo starts from deterministic random weights and learns to complete prompt
`[0]` with `[1, 2]`. It reports the mean sampled reward and the probability of
generating both target tokens in order. An optional second argument controls
the number of training steps.

## Fine-tune a compatible model

Use `Trainer::from_weights` with a `Weights` value containing the embedding,
recurrent, and output matrices for the model defined in `src/model.rs`.
Use `Trainer::new` to start from random weights. Tokenize prompts externally,
then call `train_step` with a batch of prompts and a reward callback that scores
each sampled completion. The completion length is fixed by `Config`. Use
`probabilities` for next-token inference and `weights` to export the current
policy as matrices. Exports merge any LoRA update into the output matrix.

For each prompt, the trainer samples a group and standardizes the completion
rewards within that group. It maximizes the token-level clipped policy objective
over multiple epochs with the rollout probabilities held fixed. An exact
categorical KL penalty at sampled prefixes anchors the policy to its initial
weights. The full mode updates the embedding, recurrence, and output projection.
LoRA applies a scaled low-rank update to the output projection and freezes
the base weights.

The recurrent model is a reference backend for algorithm development and tests.

## Hugging Face checkpoints

`grpo-hf` runs the GRPO loop in Rust and uses a Python worker for tensor
operations. The worker uses Transformers, PyTorch, and PEFT. It loads text
inputs for built-in model architectures, including checkpoints with sharded
SafeTensors. Model implementations come from the installed Transformers package.
The optional Kimi tokenizer setting below allows the checkpoint's tokenizer code.

Install Python 3.12 and PyTorch for your device, then install the worker
requirements. For example, for a CPU development machine:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
.venv/bin/python -m pip install -r python/requirements.txt
export GRPO_PYTHON="$PWD/.venv/bin/python"
cargo build --locked --bin grpo-hf
```

Use a JSONL dataset with one record per line. Each record takes either a plain
`prompt` or a `messages` array that is rendered by the checkpoint's chat
template, plus an expected answer.

```json
{"messages":[{"role":"user","content":"What is 2 + 2? Reply with a single digit."}],"answer":"4"}
```

Save a training job as JSON. Paths are relative to the working directory.
`model` can be a local snapshot directory or a Hugging Face model ID. For a
remote model, set `revision` to the intended revision for repeatable runs.

```json
{
  "model": "Qwen/Qwen3.5-9B",
  "dataset": "train.jsonl",
  "output": "out/qwen-adapter",
  "mode": "lora",
  "device": "cuda",
  "group_size": 8,
  "rollout_batch_size": 1,
  "max_new_tokens": 64,
  "max_context": 1024,
  "steps": 100,
  "gradient_checkpointing": true,
  "lora_targets": ["all-linear"]
}
```

```sh
cargo run --locked --release --bin grpo-hf -- train job.json
```

The default reward is a whitespace-trimmed exact match. For reasoning models,
set `"answer_marker": "Final answer:"` or `"answer_marker": "</think>"` to
compare only the text after the last marker. A missing marker scores zero.
Training still uses every generated token. For a custom reward, omit the marker and set
`reward_program` to an executable you trust. It receives a JSON object on
standard input with `prompt`, `messages`, `answer`, and `completions`. It must
write a JSON array of finite scores in completion order to standard output.
For chat templates that support it, set `"enable_thinking": false` to request
direct answers. Omit it to keep the template default. Alongside mean reward
and gradient norm, `tied_fraction` reports the fraction of prompt groups with
identical rewards. If every rank has a tied group and KL is disabled, the
trainer skips the optimizer update to avoid movement from prior momentum.

Set `warmup_steps` to ramp the learning rate linearly from the first rollout
step to the configured rate, then hold it constant. The default is no warmup.
Logs include the scheduled rate, mean KL per generated token (zero when
disabled), and fraction of token probability ratios outside the clipping range.
These last two metrics cover all ranks and optimization epochs.

Worker calls time out after `worker_timeout_seconds` (default 3600). External
scoring has a separate `reward_timeout_seconds` budget (default 300). Increase
these for slow model loads or expensive scorers.

LoRA mode saves a PEFT adapter and tokenizer. Set `merge_lora` to `true` to
save the merged SafeTensors model instead. Full mode saves the model and
tokenizer. It updates float32 parameters and allocates an
initial reference model when `kl_weight` is positive. `reference_device` can
place that copy on CPU or another CUDA device. Use `kl_weight: 0` to omit that
copy and disable the KL penalty. Set `optimizer` to `adafactor` to reduce
optimizer-state memory for large full-weight jobs. For LoRA, the frozen base serves as the
reference. The final output contains model weights for inference or a new job.

The same driver dispatches through the checkpoint's Transformers config
rather than its publisher. Native text architecture support is a prerequisite
for Phi, Gemma, Llama, Qwen, DeepSeek, Kimi, and Mistral checkpoints. The
offline smoke tests exercise local Llama and Qwen3.5 checkpoints end to end and
check backend gradients for Phi-3, Gemma 3 text, Mistral, and DeepSeek-V3.
These fixtures use generated weights. Published model variants, hardware-specific
quantization, and multimodal inputs require separate validation.

```sh
"$GRPO_PYTHON" tests/hf_smoke.py target/debug/grpo-hf
HF_HUB_OFFLINE=1 "$GRPO_PYTHON" tests/hf_architectures.py
```

## Resumable and distributed training

Set `checkpoint_dir` and `checkpoint_every` in the training job to save progress
after that many completed rollout groups per rank. A final checkpoint is also
written. For example, an interval of 10 writes `step-10/training.pt` under the
checkpoint directory. Each checkpoint contains the trained weights, optimizer
state, completed step, and each rank's PyTorch random number generator states.
Checkpoints appear atomically after writing finishes.

To continue, set `resume_from` to a step directory and `steps` to the desired
total. Use the same base weights, training dataset, hyperparameters, reward
program and process topology. Hub jobs pin the resolved base commit across
ranks and reuse that commit when resuming. Local jobs check shard names, sizes
and modification times. Resume also verifies hashes of local model and tokenizer
metadata, chat templates and the reward executable. Older checkpoints missing
required hashes cannot resume. Select a new final `output` if the previous run
already exported weights. When branching from an earlier step, use a fresh
checkpoint directory to avoid colliding with an existing step. The KL reference
continues to use the original base. Exact replay also depends on deterministic
kernels and reward scoring.

For data parallel training, each process holds one complete model replica. Use
`device: cuda` and omit `gpu_memory_gib`. The PyTorch launcher assigns one
visible GPU per local process. The CPU equivalent uses `device: cpu` and Gloo.

```sh
cargo build --locked --release --bin grpo-hf
"$GRPO_PYTHON" -m torch.distributed.run --standalone --nproc-per-node=2 --no-python target/release/grpo-hf train job.json
```

Each rank samples a group for a different dataset index. Dataset traversal
wraps at the end. Rewards are standardized inside each prompt group, and the
policy gradient and KL term are averaged across all generated tokens in the
global batch. Rank zero publishes checkpoints and final weights. All processes
must see the same input files and checkpoint directories.

Set `eval_dataset` to a separate JSONL file with the training dataset schema
to report mean held-out reward at the starting and final steps. Evaluation
uses the configured reward function and repeats the same sampling seeds at
both measurements. Its samples leave the training RNG state untouched.
The trainer saves the model before final evaluation. If scoring fails, the job
reports an error and keeps the saved output.

```sh
"$GRPO_PYTHON" tests/hf_resume.py target/debug/grpo-hf
```

## Qwen3.5-9B and MoonshotAI Kimi K2

The Qwen job above keeps the conditional-generation wrapper so that saved LoRA
module names match the published checkpoint. Text-only training targets the
language decoder's linear layers. This includes both Gated DeltaNet and full
attention projections in Qwen3.5's three-to-one layer pattern. The vision tower
stays frozen.

For Kimi K2 text checkpoints, use the same job with
`"model": "moonshotai/Kimi-K2-Instruct"`. The loader maps the `kimi_k2` config
to Transformers' native DeepSeek-V3 implementation, preserving the checkpoint's
MLA dimensions and expert routing configuration. The default PEFT targets
include attention and ordinary linear feed-forward modules. Packed routed
expert parameters stay frozen. Loading the published block-FP8 base for LoRA
expands its weights to the selected compute dtype. The trillion-parameter K2
therefore needs roughly 2 TB for BF16 base weights alone.

For snapshots using MoonshotAI's custom tokenizer, set
`"trust_tokenizer_code": true` and supply `revision` as the reviewed Hub commit
SHA, or use a reviewed local snapshot. This option executes the tokenizer's
Python code. To reload a K2 adapter, construct its base with
`native_config(model_path, revision)` from `python/hf_worker.py` and use the same
FP8 dequantization setting before calling `PeftModel.from_pretrained`.

### CUDA

Install a CUDA-enabled PyTorch wheel matching the host driver. For example,
the following selects PyTorch 2.8's CUDA 12.6 build inside the project venv.

```sh
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.8.0+cu126
.venv/bin/python -m pip install -r python/requirements.txt
.venv/bin/python tests/hf_smoke.py target/debug/grpo-hf cuda:0
```

Set `device` to `cuda:0` (or another visible GPU ordinal) to require CUDA for a
job. LoRA with `dtype: auto` uses BF16 when every selected GPU supports it
natively. For multi-GPU placement, select `cuda:0` and pass an array such as
`"gpu_memory_gib": [48, 48]`. Each entry is the base-weight budget in GiB on
the corresponding visible device. Size the budgets for the checkpoint and
leave space for activations, gradient buffers, and the optimizer. Full mode
also needs space for the reference copy when KL is enabled. The planner keeps
decoder blocks together and fails if the weights exceed the GPU budgets.
The sampler retains one step of vocabulary scores. Exact KL recomputes large
intermediate tensors in chunks during backpropagation. The policy and reference
log probabilities still take space proportional to completion length and vocabulary size.
The prompt plus `max_new_tokens` must fit the model's declared position limit.

The offline smoke test trains LoRA with reduced-size sharded checkpoints.
The Qwen fixture keeps the hybrid attention pattern and vision wrapper. The
K2 fixture includes latent attention, an initial dense layer, shared and routed
experts, and block-scaled FP8 weights. Each test reloads the adapter and checks
the probability of the rewarded token on the same prompt. These checks exercise
the training path. Use representative held-out prompts with `eval_dataset` to measure task quality.

## GGUF

Install a compatible llama.cpp build and its converter dependencies. The Rust
CLI can invoke the official converter on a local **full or merged** checkpoint,
then generate a standalone rollout using `llama-completion`.

```sh
export GRPO_GGUF_CONVERTER=/path/to/llama.cpp/convert_hf_to_gguf.py
export GRPO_LLAMA_COMPLETION=/path/to/llama.cpp/build/bin/llama-completion
cargo run --locked --release --bin grpo-hf -- gguf-export out/merged out/model.gguf
cargo run --locked --release --bin grpo-hf -- gguf-rollout out/model.gguf "The answer is" 32 42
```

GGUF export writes F16 weights. Check the converter and runtime for architecture
and tokenizer support. GGUF rollouts are for evaluation and sampling.
Training uses the Hugging Face policy and its token probabilities. The trainer
does not optimize quantized GGUF weights or use GGUF as an off-policy sampler.
