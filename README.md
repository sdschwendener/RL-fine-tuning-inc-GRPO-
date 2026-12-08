# GRPO fine-tuning in Rust

This is a CPU reference implementation of Group Relative Policy Optimization
(GRPO). It supports full-weight fine-tuning and LoRA on a small causal recurrent
language model. It uses integer token IDs and has no third-party dependencies.

## Run the demo

From the repository root with Rust 1.85.1 installed:

```sh
cargo test --locked
cargo run --locked --release -- full
cargo run --locked --release -- lora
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

The current backend is a reference model for algorithm development and tests.
Transformer integration, Hugging Face checkpoint loading, and GPU execution
are outside this initial implementation.
