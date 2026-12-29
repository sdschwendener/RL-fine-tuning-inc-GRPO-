"""Offline integration test of the Rust driver using tiny HF-format checkpoints."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from peft import PeftModel
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import Whitespace
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    FineGrainedFP8Config,
    DeepseekV3Config,
    DeepseekV3ForCausalLM,
    LlamaConfig,
    LlamaForCausalLM,
    PreTrainedTokenizerFast,
    Qwen3_5TextConfig,
    Qwen3_5Config,
    Qwen3_5ForConditionalGeneration,
)


def make_checkpoint(path, architecture):
    tokens = ["[PAD]", "[EOS]", "[UNK]", "p", "r", "b", "g", "w"]
    tokenizer = Tokenizer(BPE({token: i for i, token in enumerate(tokens)}, [], unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        eos_token="[EOS]",
        unk_token="[UNK]",
        pad_token="[PAD]",
        chat_template="{% for message in messages %}{{ message['content'] }}{% endfor %}",
    ).save_pretrained(path)
    kwargs = dict(
        vocab_size=len(tokens), hidden_size=32, intermediate_size=64,
        num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
        head_dim=8, max_position_embeddings=64, eos_token_id=1, pad_token_id=0,
    )
    torch.manual_seed(4)
    if architecture == "llama":
        model = LlamaForCausalLM(LlamaConfig(**kwargs))
    elif architecture == "kimi":
        kwargs.pop("head_dim")
        kwargs.update(
            num_hidden_layers=2, num_key_value_heads=4, first_k_dense_replace=1,
            q_lora_rank=8, kv_lora_rank=8, qk_rope_head_dim=4, qk_nope_head_dim=4,
            v_head_dim=8, moe_intermediate_size=16, n_routed_experts=4,
            n_shared_experts=1, n_group=1, topk_group=1, num_experts_per_tok=2,
        )
        model = DeepseekV3ForCausalLM(DeepseekV3Config(**kwargs))
    else:
        kwargs.update(
            num_hidden_layers=4,
            layer_types=["linear_attention"] * 3 + ["full_attention"],
            linear_num_key_heads=2, linear_num_value_heads=2,
            linear_key_head_dim=8, linear_value_head_dim=8,
        )
        model = Qwen3_5ForConditionalGeneration(Qwen3_5Config(
            text_config=Qwen3_5TextConfig(**kwargs),
            vision_config=dict(depth=1, hidden_size=16, intermediate_size=32,
                               num_heads=2, out_hidden_size=32, num_position_embeddings=16),
        ))
    # The saved inference policy suppresses the reward token. The training
    # sampler needs to use unmodified model probabilities.
    model.generation_config.suppress_tokens = [4]
    model.save_pretrained(path, max_shard_size="10KB")


    if architecture == "kimi":
        # Match K2's on-disk block-FP8 format, including individual routed experts.
        index_path = path / "model.safetensors.index.json"
        index = json.loads(index_path.read_text())
        total_bytes = 0
        for shard in path.glob("*.safetensors"):
            tensors = load_file(shard)
            for name, weight in list(tensors.items()):
                if (name.endswith(".weight") and weight.ndim == 2 and name.startswith("model.layers.")
                        and not name.endswith("mlp.gate.weight")):
                    rows, cols = weight.shape
                    blocks = weight.reshape(rows // 4, 4, cols // 4, 4)
                    scale = blocks.abs().amax(dim=(1, 3)).clamp_min(1e-12) / 448
                    tensors[name] = (blocks / scale[:, None, :, None]).reshape_as(weight).to(torch.float8_e4m3fn)
                    tensors[name + "_scale_inv"] = scale
                    index["weight_map"][name + "_scale_inv"] = shard.name
            total_bytes += sum(t.numel() * t.element_size() for t in tensors.values())
            save_file(tensors, shard, metadata={"format": "pt"})
        index["metadata"]["total_size"] = total_bytes
        index_path.write_text(json.dumps(index))
        config_path = path / "config.json"
        config = json.loads(config_path.read_text())
        config["model_type"] = "kimi_k2"
        config["quantization_config"] = {"quant_method": "fp8", "weight_block_size": [4, 4]}
        config_path.write_text(json.dumps(config))


def logits(model):
    with torch.no_grad():
        return model.eval()(input_ids=torch.tensor([[3]]), use_cache=False).logits


def run(binary, root, architecture, mode, device="cpu"):
    checkpoint = root / architecture
    if not checkpoint.exists():
        make_checkpoint(checkpoint, architecture)
    dataset = root / "prompts.jsonl"
    dataset.write_text(json.dumps({"messages": [{"role": "user", "content": "p"}], "answer": "r"}) + "\n")
    output = root / f"{architecture}-{mode}"
    job = root / "job.json"
    job.write_text(json.dumps({
        "model": str(checkpoint), "dataset": str(dataset), "output": str(output),
        "device": device, "mode": mode, "lora_rank": 2, "lora_alpha": 4,
        "steps": 3, "epochs": 2, "group_size": 24, "rollout_batch_size": 6,
        "max_new_tokens": 1, "max_context": 32, "learning_rate": 0.005,
        "gradient_checkpointing": mode == "lora",
        "optimizer": "adafactor" if architecture == "qwen" and mode == "full" else "adamw",
    }))
    result = subprocess.run(
        [binary, "train", str(job)],
        env={**os.environ, "GRPO_PYTHON": sys.executable, "HF_HUB_OFFLINE": "1"},
        text=True, stdout=subprocess.PIPE, check=True,
    )
    print(result.stdout, end="")
    steps = [line for line in result.stdout.splitlines() if line.startswith("step ")]
    assert len(steps) == 3 and any("gradient_norm" in line for line in steps), steps
    backend = json.loads(next(line[8:] for line in result.stdout.splitlines() if line.startswith("backend ")))
    expected_device = torch.device(device)
    assert all(torch.device(used).type == expected_device.type and
               (expected_device.index is None or torch.device(used).index == expected_device.index)
               for used in backend["parameter_devices"])
    auto = AutoModelForImageTextToText if architecture == "qwen" else AutoModelForCausalLM
    options = {"config": DeepseekV3Config.from_dict({
        **json.loads((checkpoint / "config.json").read_text()), "model_type": "deepseek_v3",
    })} if architecture == "kimi" else {}
    if architecture == "kimi":
        options["quantization_config"] = FineGrainedFP8Config(weight_block_size=(4, 4), dequantize=True)
    base = auto.from_pretrained(checkpoint, use_safetensors=True, **options)
    before = logits(base)
    assert base.generation_config.suppress_tokens == [4]
    if mode == "lora":
        if architecture == "qwen":
            keys = load_file(output / "adapter_model.safetensors").keys()
            assert all(".language_model." in key for key in keys)
            assert any("linear_attn" in key for key in keys) and any("self_attn" in key for key in keys)
        assert any(tensor.abs().max() > 0 for key, tensor in load_file(output / "adapter_model.safetensors").items()
                   if "lora_B" in key)
        result_model = PeftModel.from_pretrained(base, output)
    else:
        result_model = auto.from_pretrained(output, use_safetensors=True)
    assert result_model.generation_config.suppress_tokens == [4]
    after = logits(result_model)
    assert torch.isfinite(after).all()
    assert not torch.allclose(before, after)
    p_before = before.softmax(-1)[0, 0, 4].item()
    p_after = after.softmax(-1)[0, 0, 4].item()
    assert p_after > p_before, (architecture, p_before, p_after)
    print(f"{architecture} {mode} target probability {p_before:.4f} -> {p_after:.4f}", flush=True)


def check_tied_groups(binary, root):
    """Tied rewards must leave the weights alone, even once Adam has momentum."""
    scorer, calls = root / "tied_reward", root / "calls"
    scorer.write_text(f"""#!{sys.executable}
import json, sys
count = len(json.load(sys.stdin)["completions"])
with open({str(calls)!r}, "a+") as log:
    log.seek(0)
    first = not log.read()
    log.write("x")
print(json.dumps([float(first and i == 0) for i in range(count)]))
""")
    scorer.chmod(0o700)
    job, checkpoints = root / "job.json", root / "tied-checkpoints"
    job.write_text(json.dumps({
        "model": str(root / "llama"), "dataset": str(root / "prompts.jsonl"), "output": str(root / "tied"),
        "device": "cpu", "steps": 3, "max_new_tokens": 2, "learning_rate": 0.005, "kl_weight": 0.01,
        "reward_program": str(scorer), "checkpoint_dir": str(checkpoints), "checkpoint_every": 1,
    }))
    result = subprocess.run([binary, "train", str(job)], text=True, stdout=subprocess.PIPE, check=True,
                            env={**os.environ, "GRPO_PYTHON": sys.executable})
    steps = [line for line in result.stdout.splitlines() if line.startswith("step ")]
    assert "gradient_norm" in steps[0] and all(line.endswith("update skipped") for line in steps[1:]), steps

    def adapter(step):
        output = root / f"tied-{step}"
        # Resuming at the requested total trains nothing and exports the checkpoint.
        job.write_text(json.dumps({**json.loads(job.read_text()), "steps": step, "output": str(output),
                                   "resume_from": str(checkpoints / f"step-{step}")}))
        subprocess.run([binary, "train", str(job)], stdout=subprocess.DEVNULL, check=True,
                       env={**os.environ, "GRPO_PYTHON": sys.executable})
        return load_file(output / "adapter_model.safetensors")

    after_signal, after_ties = adapter(1), adapter(3)
    assert any(tensor.abs().max() > 0 for name, tensor in after_signal.items() if "lora_B" in name)
    assert all(torch.equal(tensor, after_ties[name]) for name, tensor in after_signal.items())
    print("tied groups left the weights unchanged", flush=True)


def check_alternate_answers(binary, root):
    dataset, job = root / "alternates.jsonl", root / "job.json"
    # The model cannot write "7", so any reward comes from the alternates.
    dataset.write_text(json.dumps({"prompt": "p", "answer": "7", "alternate_answers": ["r", "b", "g", "w", "p"]}) + "\n")
    job.write_text(json.dumps({
        "model": str(root / "llama"), "dataset": str(dataset), "eval_dataset": str(dataset),
        "output": str(root / "alternates"), "device": "cpu", "steps": 1, "group_size": 24, "max_new_tokens": 1,
    }))
    result = subprocess.run([binary, "train", str(job)], text=True, stdout=subprocess.PIPE, check=True,
                            env={**os.environ, "GRPO_PYTHON": sys.executable})
    scores = [float(line.rsplit(" ", 1)[1]) for line in result.stdout.splitlines() if line.startswith("evaluation ")]
    assert len(scores) == 2 and min(scores) > 0, result.stdout
    print("alternate answers earned reward", flush=True)


def check_prompt_scores(binary, root):
    """With zero steps, the engine only evaluates and reports each prompt's pass rate."""
    scorer, dataset, job, rates = (root / name for name in ("rate_reward", "rates.jsonl", "job.json", "rates.json"))
    scorer.write_text(f"""#!{sys.executable}
import json, sys
row = json.load(sys.stdin)
count = len(row["completions"])
print(json.dumps([float(i < count * float(row["answer"])) for i in range(count)]))
""")
    scorer.chmod(0o700)
    expected = [1.0, 0.0, 0.25]
    dataset.write_text("".join(json.dumps({"prompt": "p", "answer": str(rate)}) + "\n" for rate in expected))
    job.write_text(json.dumps({
        "model": str(root / "llama"), "dataset": str(dataset), "eval_dataset": str(dataset), "eval_rewards": str(rates),
        "output": str(root / "rates"), "device": "cpu", "steps": 0, "max_new_tokens": 1, "reward_program": str(scorer),
    }))
    result = subprocess.run([binary, "train", str(job)], text=True, stdout=subprocess.PIPE, check=True,
                            env={**os.environ, "GRPO_PYTHON": sys.executable})
    assert json.loads(rates.read_text()) == expected
    assert result.stdout.count("evaluation step 0") == 1 and "\nstep " not in result.stdout, result.stdout
    print("each prompt's pass rate was reported without training", flush=True)


def check_adapter(binary, root):
    """An adapter loaded with `adapter` scores exactly as it did when trained."""
    dataset = root / "prompts.jsonl"
    common = {"model": str(root / "llama"), "dataset": str(dataset), "eval_dataset": str(dataset), "device": "cpu",
              "group_size": 24, "max_new_tokens": 1, "seed": 7}

    def evaluate(name, **job):
        path = root / f"{name}.json"
        path.write_text(json.dumps({**common, "output": str(root / name), **job}))
        out = subprocess.run([binary, "train", str(path)], text=True, stdout=subprocess.PIPE, check=True,
                             env={**os.environ, "GRPO_PYTHON": sys.executable}).stdout
        return [line.split("mean_reward ")[1] for line in out.splitlines() if line.startswith("evaluation step")]

    base, trained = evaluate("adapter-train", steps=8, epochs=8, learning_rate=0.2)
    assert base != trained, (base, trained)
    assert evaluate("adapter-eval", steps=0, adapter=str(root / "adapter-train")) == [trained]
    assert evaluate("base-eval", steps=0) == [base]
    print(f"a saved adapter scored {trained} again, against {base} for the base model", flush=True)


def check_evaluation_options(binary, root):
    """Greedy evaluation repeats one answer; batched sampling writes every answer."""
    dataset = root / "prompts.jsonl"

    def evaluate(name, **job):
        files = {key: root / f"{name}-{key}" for key in ("answers", "rewards")}
        path = root / f"{name}.json"
        path.write_text(json.dumps({
            "model": str(root / "llama"), "dataset": str(dataset), "eval_dataset": str(dataset), "device": "cpu",
            "steps": 0, "max_new_tokens": 2, "group_size": 4, "output": str(root / name),
            "eval_answers": str(files["answers"]), "eval_rewards": str(files["rewards"]), **job,
        }))
        subprocess.run([binary, "train", str(path)], text=True, stdout=subprocess.PIPE, check=True,
                       env={**os.environ, "GRPO_PYTHON": sys.executable})
        answers = [json.loads(line) for line in files["answers"].read_text().splitlines()]
        return answers, json.loads(files["rewards"].read_text())

    greedy, _ = evaluate("greedy", eval_temperature=0, seed=1)
    again, _ = evaluate("greedy-again", eval_temperature=0, seed=2)
    assert len(greedy) == 4 and len({a["answer"] for a in greedy}) == 1 and greedy == again, (greedy, again)
    sampled, rewards = evaluate("batched", rollout_batch_size=4, eval_temperature=0.7, eval_top_p=0.9)
    assert len(sampled) == 4 and rewards == [sum(a["reward"] for a in sampled) / 4], (sampled, rewards)
    assert all("key" in a for a in sampled), sampled
    print("greedy evaluation repeated one answer, and batched answers were written", flush=True)


def check_prompts_per_step(binary, root):
    """Two prompt groups per step, with reward shaping, report length and truncation."""
    dataset = root / "two-prompts.jsonl"
    dataset.write_text("".join(json.dumps({"prompt": p, "answer": "r"}) + "\n" for p in ("p", "q")))
    job = root / "batched-train.json"
    job.write_text(json.dumps({
        "model": str(root / "llama"), "dataset": str(dataset), "output": str(root / "batched-train"), "device": "cpu",
        "steps": 2, "prompts_per_step": 2, "group_size": 4, "max_new_tokens": 2, "require_stop": True,
        "length_penalty": 0.1,
    }))
    out = subprocess.run([binary, "train", str(job)], text=True, stdout=subprocess.PIPE, check=True,
                         env={**os.environ, "GRPO_PYTHON": sys.executable}).stdout
    steps = [line for line in out.splitlines() if line.startswith("step ")]
    assert len(steps) == 2 and all("answer_length" in s and "truncated_fraction" in s for s in steps), steps
    print("two prompts per step trained, with answer length and truncation reported", flush=True)


def check_distillation(binary, root, family="llama"):
    """On-policy distillation moves the student toward the teacher's preference."""
    job = root / f"distill-{family}.json"
    output = root / f"distilled-{family}"
    job.write_text(json.dumps({
        "model": str(root / family), "teacher": str(root / f"{family}-full"), "dataset": str(root / "prompts.jsonl"),
        "output": str(output), "device": "cpu", "mode": "lora", "lora_rank": 2, "lora_alpha": 4,
        "steps": 4, "group_size": 8, "max_new_tokens": 1, "learning_rate": 0.05, "kl_weight": 0,
    }))
    out = subprocess.run([binary, "train", str(job)], text=True, stdout=subprocess.PIPE, check=True,
                         env={**os.environ, "GRPO_PYTHON": sys.executable}).stdout
    steps = [line for line in out.splitlines() if line.startswith("step ")]
    assert len(steps) == 4 and all("teacher_kl" in s and "update skipped" not in s for s in steps), steps
    if family != "llama":
        print(f"{family} distillation trained with a {family} teacher", flush=True)
        return
    base = AutoModelForCausalLM.from_pretrained(root / "llama", use_safetensors=True)
    teacher = AutoModelForCausalLM.from_pretrained(root / "llama-full", use_safetensors=True)
    p = {name: logits(m).softmax(-1)[0, 0, 4].item() for name, m in
         [("base", base), ("teacher", teacher), ("student", PeftModel.from_pretrained(
             AutoModelForCausalLM.from_pretrained(root / "llama", use_safetensors=True), output))]}
    assert p["base"] < p["student"] and p["base"] < p["teacher"], p
    print(f"distillation moved the target probability {p['base']:.4f} -> {p['student']:.4f} "
          f"(teacher {p['teacher']:.4f})", flush=True)


def check_final_eval_failure(binary, root):
    output = root / "merged"
    scorer = root / "reward"
    scorer.write_text(f"""#!{sys.executable}
import json, os, sys, time
if os.path.exists({str(output)!r}):
    time.sleep(15)
print(json.dumps([0] * len(json.load(sys.stdin)["completions"])))
""")
    scorer.chmod(0o700)
    job = root / "job.json"
    dataset = str(root / "prompts.jsonl")
    job.write_text(json.dumps({
        "model": str(root / "qwen"), "output": str(output), "device": "cpu",
        "dataset": dataset, "eval_dataset": dataset, "steps": 1, "max_new_tokens": 1,
        "reward_program": str(scorer), "reward_timeout_seconds": 1, "merge_lora": True,
    }))
    result = subprocess.run([binary, "train", str(job)], text=True, capture_output=True,
                            env={**os.environ, "GRPO_PYTHON": sys.executable}, timeout=60)
    assert result.returncode and "timed out" in result.stderr, result.stderr
    assert "tied_fraction 1.000" in result.stdout
    assert load_file(output / "model.safetensors")


if __name__ == "__main__":
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        for family, training_mode in [("llama", "lora"), ("llama", "full"), ("qwen", "lora"), ("qwen", "full"), ("kimi", "lora")]:
            run(str(Path(sys.argv[1]).resolve()), root, family, training_mode, sys.argv[2] if len(sys.argv) > 2 else "cpu")
        check_final_eval_failure(sys.argv[1], root)
        check_tied_groups(sys.argv[1], root)
        check_alternate_answers(sys.argv[1], root)
        check_prompt_scores(sys.argv[1], root)
        check_adapter(sys.argv[1], root)
        check_evaluation_options(sys.argv[1], root)
        check_prompts_per_step(sys.argv[1], root)
        check_distillation(sys.argv[1], root)
        check_distillation(sys.argv[1], root, "qwen")
