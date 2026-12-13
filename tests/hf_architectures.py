"""Offline trainable-backend checks for additional architecture families."""

from pathlib import Path
import sys
import tempfile

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import (
    AutoModelForCausalLM,
    DeepseekV3Config,
    Gemma3TextConfig,
    MistralConfig,
    Phi3Config,
    PreTrainedTokenizerFast,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from hf_worker import Worker, exact_kl


def check(path, config):
    tokenizer = Tokenizer(WordLevel({str(i): i for i in range(8)}, unk_token="0"))
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, eos_token="1", pad_token="0").save_pretrained(path)
    AutoModelForCausalLM.from_config(config).save_pretrained(path)
    worker = Worker()
    info = worker.load({
        "model": str(path), "revision": None, "device": "cpu", "mode": "lora",
        "kl_weight": 0.01, "gradient_checkpointing": False, "seed": 42, "dtype": "float32",
        "learning_rate": 0.005, "optimizer": "adamw", "lora_targets": ["all-linear"], "lora_rank": 2, "lora_alpha": 4,
    })
    worker.answer_marker = "5"
    assert worker.reward_text([5, 3, 5, 4]).strip() == "4"
    assert worker.reward_text([4]) == ""
    worker.answer_marker = worker.tokenizer.eos_token
    assert worker.reward_text([3, 1, 4]) == "4"
    worker.answer_marker = None
    sampled = worker.sample({"prompt": [3], "length": 3, "count": 2})
    assert len(sampled) == 2
    for complet in sampled:
        rescored = worker.score({"prompt": [3], "completion": complet["tokens"]})
        torch.testing.assert_close(torch.tensor(rescored), torch.tensor(complet["old"]))
        worker.backward({"gradient": [0.0] * len(rescored), "kl_scale": 0.0})
    example = {"prompt": [3], "completion": [4]}
    old, = worker.score(example)
    worker.backward({"gradient": [-1.0], "kl_scale": 0.01})
    assert worker.step({}) > 0
    new, = worker.score(example)
    assert new > old, (info, old, new)
    print(info, flush=True)


if __name__ == "__main__":
    shared = dict(
        vocab_size=8, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=64,
        eos_token_id=1, pad_token_id=0,
    )
    models = [
        Phi3Config(original_max_position_embeddings=64, **shared),
        Gemma3TextConfig(head_dim=8, query_pre_attn_scalar=8, **shared),
        MistralConfig(**shared),
        DeepseekV3Config(
            **shared, first_k_dense_replace=0, moe_intermediate_size=16,
            q_lora_rank=8, kv_lora_rank=8, qk_rope_head_dim=4, qk_nope_head_dim=4,
            v_head_dim=8, n_routed_experts=4, n_shared_experts=1,
            n_group=1, topk_group=1, num_experts_per_tok=2,
        ),
    ]
    torch.manual_seed(42)
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as temporary:
        for model in models:
            check(Path(temporary) / model.model_type, model)

    logs = torch.randn(5, 17).log_softmax(-1).requires_grad_()
    anchor = torch.randn_like(logs).log_softmax(-1)
    reference = (logs.exp() * (logs - anchor)).sum()
    chunked = exact_kl(logs, anchor, chunk_size=13)
    torch.testing.assert_close(chunked, reference)
    torch.testing.assert_close(torch.autograd.grad(chunked, logs), torch.autograd.grad(reference, logs))
