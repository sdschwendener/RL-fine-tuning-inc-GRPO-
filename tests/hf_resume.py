"""Compare interrupted and uninterrupted runs through the Rust CLI."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch
from safetensors.torch import load_file

from hf_smoke import make_checkpoint


def check_global_update(job, saved):
    """Independently differentiate the pooled GRPO loss for two unequal-length groups."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
    from hf_worker import Worker

    policy = Worker()
    policy.load({
        **job, "checkpoint_dir": None, "revision": None, "dtype": "float32",
        "lora_targets": ["all-linear"], "optimizer": "adamw", "kl_weight": 0.01,
    })
    batches = []
    counts = []
    for rank, prompt_text, answer in [(0, "p", "r"), (1, "p b", "b")]:
        torch.manual_seed(job["seed"] + rank)
        prompt = policy.encode({"prompt": prompt_text, "messages": None, "limit": 1022})
        samples = []
        for _ in range(job["group_size"] // job["rollout_batch_size"]):
            samples.extend(policy.sample({"count": job["rollout_batch_size"], "prompt": prompt, "length": 2}))
        counts.append(sum(len(sample["tokens"]) for sample in samples))
        scores = torch.tensor([float(sample["text"].strip() == answer) for sample in samples])
        advantages = (scores - scores.mean()) / scores.std(unbiased=False).clamp_min(1e-8)
        batches.extend(zip([prompt] * len(samples), samples, advantages))
    assert counts[0] != counts[1], counts
    for _ in range(job["epochs"]):
        for prompt, sample, advantage in batches:
            tokens = prompt + sample["tokens"]
            with torch.no_grad(), policy.model.disable_adapter():
                anchor = policy.distribution(policy.model, tokens, len(prompt) - 1)
            logs = policy.distribution(policy.model, tokens, len(prompt) - 1)
            selected = logs.gather(1, torch.tensor(sample["tokens"])[:, None]).flatten()
            ratio = (selected - torch.tensor(sample["old"])).exp()
            objective = torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage)
            kl = (logs.exp() * (logs - anchor)).sum()
            ((-objective.sum() + 0.01 * kl) / sum(counts)).backward()
        policy.step({})
    for key, moment in policy.optimizer.state_dict()["state"].items():
        torch.testing.assert_close(moment["exp_avg"], saved["optimizer"]["state"][key]["exp_avg"],
                                   rtol=1e-4, atol=1e-7)
    print(f"Two-rank optimizer moments matched pooled-token reference, token counts {counts}", flush=True)


def run_case(root, binary, family, mode, ranks):
    root.mkdir()
    base = root / "base"
    make_checkpoint(base, family)
    dataset = root / "data.jsonl"
    dataset.write_text('{"prompt":"p","answer":"r"}\n{"prompt":"p b","answer":"b"}\n')
    job_path = root / "job.json"
    job = dict(model=str(base), dataset=str(dataset), output=str(root / "final"),
               checkpoint_dir=str(root / "checkpoints"), checkpoint_every=1,
               device="cpu", mode=mode, seed=43 if ranks > 1 else 42, group_size=12, rollout_batch_size=4,
               max_new_tokens=2, steps=2, epochs=2, learning_rate=0.01,
               optimizer="adafactor" if mode == "full" else "adamw",
               lora_rank=2, lora_alpha=4, gradient_checkpointing=True)
    if family == "kimi":
        # This seed gives step 1 untied rewards, so its checkpoint has optimizer state.
        job.update(warmup_steps=2, seed=44)
    command = [str(binary), "train", str(job_path)]
    if ranks > 1:
        command = [sys.executable, "-m", "torch.distributed.run", "--standalone",
                   f"--nproc-per-node={ranks}", "--no-python", *command]
    env = {**os.environ, "GRPO_PYTHON": sys.executable, "HF_HUB_OFFLINE": "1",
           "OMP_NUM_THREADS": "1", "TOKENIZERS_PARALLELISM": "false"}
    job_path.write_text(json.dumps(job))
    first = subprocess.run(command, env=env, capture_output=True, text=True)
    if first.returncode:
        raise RuntimeError(first.stderr)
    assert '"world_size":' + str(ranks) in first.stdout
    assert any("gradient_norm" in s for s in first.stdout.splitlines() if s.startswith("step "))
    step_one = root / "checkpoints" / "step-1"
    saved = torch.load(step_one / "training.pt", weights_only=True, map_location="cpu")
    assert saved["completed"] == 1 and saved["optimizer"]["state"]
    if family == "kimi":
        assert saved["optimizer"]["param_groups"][0]["lr"] == job["learning_rate"] / 2
        final = torch.load(root / "checkpoints/step-2/training.pt", weights_only=True, map_location="cpu")
        assert final["optimizer"]["param_groups"][0]["lr"] == job["learning_rate"]
    assert len(saved["rng"]) == ranks
    if family == "qwen" and ranks == 2:
        check_global_update(job, saved)
    if ranks > 1:
        assert not torch.equal(saved["rng"][0]["cpu"], saved["rng"][1]["cpu"])
    held_out = root / "eval.jsonl"
    held_out.write_text('{"prompt":"g p","answer":"r"}\n{"prompt":"w b","answer":"b"}\n{"prompt":"r g","answer":"b"}\n')
    job.update(resume_from=str(step_one), output=str(root / "resumed"), eval_dataset=str(held_out), eval_rewards=str(root / "rewards.json"),
               checkpoint_dir=None, checkpoint_every=0)
    job_path.write_text(json.dumps(job))
    second = subprocess.run(command, env=env, capture_output=True, text=True)
    if second.returncode:
        raise RuntimeError(second.stderr)
    assert [s for s in first.stdout.splitlines() if s.startswith("step 2 ")] == [
        s for s in second.stdout.splitlines() if s.startswith("step ")]
    metrics = [line for line in second.stdout.splitlines() if line.startswith("evaluation step ")]
    assert [line.split()[2:5] for line in metrics] == [["1", "prompts", "3"], ["2", "prompts", "3"]]
    assert all(0 <= float(line.rsplit(" ", 1)[-1]) <= 1 for line in metrics)
    rewards = json.loads((root / "rewards.json").read_text())
    assert len(rewards) == 3 and abs(sum(rewards) / 3 - float(metrics[-1].rsplit(" ", 1)[-1])) < 1e-6, rewards
    name = "adapter_model.safetensors" if mode == "lora" else "model.safetensors"
    expected = load_file(root / "final" / name)
    actual = load_file(root / "resumed" / name)
    assert actual.keys() == expected.keys()
    for key in expected:
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
    print(f"{family} {mode}, world size {ranks}: {len(expected)} tensors identical after resume", flush=True)
    if family in {"kimi", "llama"}:
        changed = dataset if family == "kimi" else base / "chat_template.jinja"
        changed.write_text(changed.read_text() + "\n")
        job["output"] = str(root / "invalid")
        job_path.write_text(json.dumps(job))
        invalid = subprocess.run(command, env=env, capture_output=True, text=True)
        assert invalid.returncode and "checkpoint job, dataset, or process topology differs" in invalid.stderr
        assert not (root / "invalid").exists()


if __name__ == "__main__":
    torch.set_num_threads(1)
    binary = Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        for family, mode, ranks in [("qwen", "lora", 2), ("kimi", "lora", 2), ("llama", "full", 1)]:
            run_case(Path(tmp) / family, binary, family, mode, ranks)
