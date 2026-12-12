"""Hardware-independent regression checks for the CUDA placement planner."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import AutoModelForCausalLM, LlamaConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from hf_worker import device_for, gpu_layer_map


class PlacementTests(unittest.TestCase):
    @patch("torch.cuda.device_count", return_value=2)
    @patch("torch.cuda.is_available", return_value=True)
    def test_visible_ordinals(self, _available, _count):
        self.assertEqual(device_for("cuda:1"), torch.device("cuda:1"))
        with self.assertRaisesRegex(ValueError, "visible device range"):
            device_for("cuda:2")

    @patch("torch.cuda.device_count", return_value=2)
    def test_layer_budgets(self, _count):
        # Plan with meta tensors. The model is larger than 1 GiB at BF16.
        config = LlamaConfig(hidden_size=2048, intermediate_size=4096,
                             num_hidden_layers=22, num_attention_heads=16,
                             num_key_value_heads=4, vocab_size=256)
        placement = gpu_layer_map(AutoModelForCausalLM, config, torch.bfloat16, [1, 1])
        self.assertEqual(set(placement.values()), {0, 1})
        with self.assertRaisesRegex(ValueError, "exceed"):
            gpu_layer_map(AutoModelForCausalLM, config, torch.bfloat16, [1])


if __name__ == "__main__":
    unittest.main()
