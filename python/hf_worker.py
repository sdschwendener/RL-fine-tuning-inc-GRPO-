"""Tensor and checkpoint operations for the Rust GRPO driver."""

import contextlib
import hashlib
import inspect
import json
import re
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import traceback

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.checkpoint import checkpoint
from transformers.utils.hub import cached_file, extract_commit_hash
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
    GenerationConfig,
    DeepseekV3Config,
    PreTrainedConfig,
)


def device_for(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("supported devices are cpu and cuda")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this PyTorch installation")
    if device.type == "cuda":
        index = torch.cuda.current_device() if device.index is None else device.index
        if index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device {index} is outside the visible device range")
        return torch.device("cuda", index)
    return device


def native_config(model_path, revision=None):
    options = {"revision": revision}
    data, _ = PreTrainedConfig.get_config_dict(model_path, **options)
    if data.get("model_type") == "kimi_k2":
        # K2 uses the DeepSeek-V3 decoder with K2's own MLA and MoE dimensions.
        return DeepseekV3Config.from_dict({**data, "model_type": "deepseek_v3"})
    return AutoConfig.from_pretrained(model_path, trust_remote_code=False, **options)


def base_revision(model_path, requested, resume_state):
    if Path(model_path).is_dir():
        return requested
    revision = requested
    if resume_state is not None:
        previous = resume_state["signature"]
        if previous["model"] == model_path and previous["revision"] == requested:
            revision = previous["commit"]
            if re.fullmatch("[a-fA-F0-9]{40}", requested or "") and revision != requested.lower():
                raise ValueError("checkpoint commit differs from the pinned revision")
    config_path = cached_file(model_path, "config.json", revision=revision)
    commit = extract_commit_hash(config_path, None)
    if commit is None:
        raise ValueError(f"could not resolve a snapshot commit for {model_path}")
    return commit


def sha256(path):
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def gpu_layer_map(auto_class, config, dtype, limits):
    from accelerate import init_empty_weights, infer_auto_device_map

    with init_empty_weights(include_buffers=True):
        skeleton = auto_class.from_config(config, dtype=dtype)
    skeleton.tie_weights()
    placement = infer_auto_device_map(
        skeleton, dtype=dtype,
        max_memory={i: gib * 1024**3 for i, gib in enumerate(limits)},
        no_split_module_classes=list(skeleton._no_split_modules),
    )
    if any(device not in range(len(limits)) for device in placement.values()):
        raise ValueError("base weights exceed the GPU memory budgets; increase the budgets or GPU count")
    return placement


def native_bf16(device):
    with torch.cuda.device(device):
        return torch.cuda.is_bf16_supported(including_emulation=False)


@contextlib.contextmanager
def staged_directory(path):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}-", dir=target.parent))
    try:
        yield staging
        staging.rename(target)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def exact_kl(logs, anchor, chunk_size=1 << 20):
    """Recompute large KL intermediates in bounded chunks during backward."""
    def contribution(policy, reference):
        return (policy.exp() * (policy - reference.to(policy.device))).sum()

    if logs.numel() <= chunk_size:
        return contribution(logs, anchor)
    return sum(
        checkpoint(contribution, p, q, use_reentrant=False)
        for p, q in zip(logs.flatten().split(chunk_size), anchor.flatten().split(chunk_size), strict=True)
    )


class PolicyScores(torch.nn.Module):
    """DDP must track the same differentiable forward that supplies the policy gradient."""

    def __init__(self, model, recompute):
        super().__init__()
        self.model = model
        self.recompute = recompute

    def forward(self, tokens, start):
        return Worker.distribution(self.model, tokens, start, self.recompute)


class Worker:
    def load(self, request):
        self.world = int(os.environ.get("WORLD_SIZE", "1"))
        requested_device = request["device"]
        if self.world > 1:
            if request.get("gpu_memory_gib"):
                raise ValueError("data parallel workers each require their own model replica")
            if requested_device.startswith("cuda:"):
                raise ValueError("use device=cuda under torchrun so each rank gets its local GPU")
            if requested_device == "cuda" or (requested_device == "auto" and torch.cuda.is_available()):
                requested_device = f"cuda:{int(os.environ['LOCAL_RANK'])}"
        self.device = device_for(requested_device)
        self.mode = request["mode"]
        self.answer_marker = request.get("answer_marker")
        self.use_kl = request["kl_weight"] > 0
        self.checkpointing = request["gradient_checkpointing"]
        self.reference = None
        self.pending = None
        torch.manual_seed(request["seed"])
        if self.device.type == "cpu":
            torch.set_num_threads(min(torch.get_num_threads(), 4))
        limits = request.get("gpu_memory_gib", [])
        if limits and (self.device.type != "cuda" or self.device.index != 0
                       or len(limits) > torch.cuda.device_count() or min(limits) <= 0):
            raise ValueError("gpu_memory_gib requires cuda:0 and one positive budget per participating GPU")
        devices = [torch.device("cuda", i) for i in range(len(limits))] if limits else [self.device]
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
        if self.world > 1:
            dist.init_process_group(backend="nccl" if self.device.type == "cuda" else "gloo")
        self.rank = dist.get_rank() if self.world > 1 else 0
        bf16 = self.device.type == "cuda" and all(native_bf16(device) for device in devices)
        if self.world > 1:
            supported = torch.tensor(int(bf16), device=self.device)
            dist.all_reduce(supported, op=dist.ReduceOp.MIN)
            bf16 = bool(supported.item())
        dtype_name = request["dtype"]
        if dtype_name == "bfloat16" and self.device.type == "cuda" and not bf16:
            raise ValueError("bfloat16 requires native BF16 support on every selected GPU")
        if self.mode == "full" and dtype_name == "bfloat16":
            raise ValueError("full-weight updates currently require float32 parameters")
        if dtype_name == "auto":
            dtype_name = (
                "bfloat16"
                if self.mode == "lora"
                and self.device.type == "cuda"
                and bf16
                else "float32"
            )
        dtype = getattr(torch, dtype_name)
        model_path = request["model"]
        resume_state = None
        if request.get("resume_from"):
            resume_state = torch.load(
                Path(request["resume_from"]) / "training.pt", mmap=True,
                map_location="cpu", weights_only=True,
            )
        revision = base_revision(model_path, request["revision"], resume_state) if self.rank == 0 else None
        if self.world > 1:
            versions = [revision]
            dist.broadcast_object_list(versions, src=0)
            revision = versions[0]
        if request.get("checkpoint_dir") or request.get("resume_from"):
            # The teacher shapes training but not the saved state, so a checkpoint can
            # be exported or scored without loading it again.
            excluded = {"op", "steps", "output", "resume_from", "checkpoint_dir", "checkpoint_every", "merge_lora", "eval_dataset",
                        "teacher"}
            self.signature = {k: v for k, v in request.items() if k not in excluded}
            self.signature["dataset_sha256"] = sha256(request["dataset"])
            if request.get("reward_program"):
                program = shutil.which(request["reward_program"])
                if not program:
                    raise ValueError("reward_program executable not found")
                self.signature["reward_sha256"] = sha256(program)
            self.signature.update(world=self.world, resolved_dtype=dtype_name, device_type=self.device.type,
                                  commit=revision)
            base = Path(model_path)
            if base.is_dir():
                self.signature["local_metadata"] = {
                    str(file.relative_to(base)): sha256(file)
                    for pattern in ("*config.json", "tokenizer.json", "special_tokens_map.json", "added_tokens.json",
                                    "vocab.*", "merges.txt", "*.model", "*.tiktoken", "*.py", "*.jinja", "chat_templates/*.jinja")
                    for file in base.glob(pattern) if file.is_file()
                }
                self.signature["local_shards"] = {
                    file.name: (file.stat().st_size, file.stat().st_mtime_ns)
                    for file in base.glob("*.safetensors")
                }
            if resume_state is not None:
                if resume_state["version"] != 1 or resume_state["signature"] != self.signature:
                    raise ValueError("checkpoint job, dataset, or process topology differs from this run")

        common = {"revision": revision, "trust_remote_code": False}
        config = native_config(model_path, revision)
        if self.mode == "full" and getattr(config, "quantization_config", None) is not None:
            raise ValueError("full-weight updates require an unquantized checkpoint")
        trust_tokenizer = request.get("trust_tokenizer_code", False)
        if trust_tokenizer and not Path(model_path).is_dir() and not re.fullmatch("[a-fA-F0-9]{40}", request["revision"] or ""):
            raise ValueError("pin revision to a full commit SHA to execute custom Hub tokenizer code")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, config=config, revision=revision, trust_remote_code=trust_tokenizer,
        )
        self.chat_options = {}
        if request.get("enable_thinking") is not None:
            self.chat_options["enable_thinking"] = request["enable_thinking"]
        config_type = type(config)
        has_vision = getattr(config, "vision_config", None) is not None
        supports_image_text = config_type in AutoModelForImageTextToText._model_mapping
        if has_vision and supports_image_text:
            # Preserve the published module layout when saving an adapter.
            auto_class = AutoModelForImageTextToText
        elif config_type in AutoModelForCausalLM._model_mapping:
            auto_class = AutoModelForCausalLM
        elif supports_image_text:
            auto_class = AutoModelForImageTextToText
        else:
            raise ValueError(f"no native causal generation backend for {config.model_type}")
        arguments = {
            **common,
            "use_safetensors": True,
            "dtype": dtype,
            "config": config,
            # Use the architecture's native CUDA attention dispatch when available.
            **({"attn_implementation": "eager"} if self.device.type == "cpu" else {}),
        }
        quantization = getattr(config, "quantization_config", None)
        if isinstance(quantization, dict) and quantization.get("quant_method") == "fp8":
            # Expand FP8 blocks before attaching standard PEFT linear adapters.
            from transformers import FineGrainedFP8Config
            arguments["quantization_config"] = FineGrainedFP8Config.from_dict(
                {**quantization, "dequantize": True}
            )
        placement = gpu_layer_map(auto_class, config, dtype, limits) if limits else {"": str(self.device)}
        self.model = auto_class.from_pretrained(model_path, device_map=placement, **arguments)
        self.input_device = self.model.get_input_embeddings().weight.device
        if self.mode == "lora" and request.get("adapter"):
            from peft import PeftModel

            # Continue an existing adapter; its own configuration applies.
            self.model = PeftModel.from_pretrained(self.model, request["adapter"], is_trainable=True)
        elif self.mode == "lora":
            from peft import LoraConfig, get_peft_model

            targets = request["lora_targets"]
            text_only = config.model_type in {"qwen3_5", "kimi_k25"}
            self.model = get_peft_model(
                self.model,
                LoraConfig(
                    task_type="CAUSAL_LM",
                    r=request["lora_rank"],
                    lora_alpha=request["lora_alpha"],
                    target_modules="all-linear" if targets == ["all-linear"] else targets,
                    exclude_modules=r"(?!model\.language_model\.).*" if text_only else None,
                    bias="none",
                    revision=revision,
                ),
            )
        elif self.use_kl:
            reference_placement = ({"": str(device_for(request["reference_device"]))}
                                   if request["reference_device"] else placement)
            self.reference = auto_class.from_pretrained(
                model_path, device_map=reference_placement, **arguments
            ).eval().requires_grad_(False)
        self.teacher = None
        if request.get("teacher"):
            teacher_tokenizer = AutoTokenizer.from_pretrained(request["teacher"])
            if teacher_tokenizer.get_vocab() != self.tokenizer.get_vocab():
                raise ValueError("the teacher must share the student's tokenizer")
            # Same family as the student, so the student's model class applies.
            self.teacher = auto_class.from_pretrained(
                request["teacher"], dtype=dtype, use_safetensors=True, device_map={"": str(self.device)},
                **({"attn_implementation": "eager"} if self.device.type == "cpu" else {}),
            ).eval().requires_grad_(False)
        self.model.eval()
        self.trainable = [p for p in self.model.parameters() if p.requires_grad]
        if not self.trainable:
            raise ValueError("no trainable parameters")
        if request["optimizer"] == "adafactor":
            from transformers.optimization import Adafactor

            self.optimizer = Adafactor(
                self.trainable, lr=request["learning_rate"],
                relative_step=False, scale_parameter=False,
            )
        else:
            self.optimizer = torch.optim.AdamW(
                self.trainable, lr=request["learning_rate"], weight_decay=0.0, foreach=False
            )
        self.optimizer.zero_grad(set_to_none=True)
        self.scorer = PolicyScores(self.model, self.checkpointing)
        if self.world > 1:
            device_ids = [self.device.index] if self.device.type == "cuda" else None
            self.scorer = DistributedDataParallel(
                self.scorer, device_ids=device_ids, find_unused_parameters=True, broadcast_buffers=False,
            )
            # Adapter initialization is shared, rollout streams are independent.
            torch.manual_seed((request["seed"] + self.rank) % (1 << 64))
        self.cuda_devices = sorted({p.device.index for p in self.model.parameters() if p.is_cuda})
        completed = self.restore(resume_state) if resume_state is not None else 0
        eos = self.model.generation_config.eos_token_id
        if eos is None:
            eos = self.tokenizer.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [] if eos is None else [eos])
        self.pad = self.tokenizer.pad_token_id
        if self.pad is None:
            self.pad = min(self.eos, default=0)
        return {
            "rank": self.rank,
            "world_size": self.world,
            "completed_steps": completed,
            "architecture": config.model_type,
            "mode": self.mode,
            "device": str(self.device),
            "parameter_devices": sorted({str(p.device) for p in self.model.parameters()}),
            "dtype": dtype_name,
            "trainable_parameters": sum(p.numel() for p in self.trainable),
        }

    def encode(self, request):
        if request["messages"] is not None:
            prompt = self.tokenizer.apply_chat_template(
                request["messages"], add_generation_prompt=True, tokenize=False, **self.chat_options
            )
            tokens = self.tokenizer.encode(prompt, add_special_tokens=False)
        else:
            tokens = self.tokenizer.encode(request["prompt"], add_special_tokens=True)
        if not tokens or len(tokens) > request["limit"]:
            raise ValueError(f"prompt has {len(tokens)} tokens; expected 1..{request['limit']}")
        text_config = self.model.config.get_text_config()
        if max(tokens) >= text_config.vocab_size:
            raise ValueError("prompt contains a token outside the model vocabulary")
        return tokens

    @staticmethod
    def distribution(model, tokens, start, recompute=False):
        device = model.get_input_embeddings().weight.device
        # Each input token predicts its successor. The final sampled token is
        # a target only. Avoid projecting the prompt through a large vocabulary.
        ids = torch.tensor([tokens[:-1]], device=device)
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        suffix_only = "logits_to_keep" in inspect.signature(base.forward).parameters

        def forward(input_ids):
            kwargs = {"logits_to_keep": input_ids.shape[1] - start} if suffix_only else {}
            output = model(input_ids=input_ids, use_cache=False, return_dict=True, **kwargs)
            return output.logits[0] if suffix_only else output.logits[0, start:]

        logits = checkpoint(forward, ids, use_reentrant=False) if recompute else forward(ids)
        return logits.float().log_softmax(dim=-1)

    @torch.no_grad()
    def teacher_scores(self, request):
        """The teacher's log-probability of each sampled completion token."""
        prompt, completion = request["prompt"], request["completion"]
        logs = self.distribution(self.teacher, prompt + completion, len(prompt) - 1)
        ids = torch.tensor(completion, device=logs.device).unsqueeze(-1)
        return logs.gather(-1, ids).squeeze(-1).tolist()

    def reward_text(self, tokens):
        marker = self.answer_marker
        if marker and marker in self.tokenizer.all_special_tokens:
            # Split before decoding, which discards special tokens such as </think>.
            boundary = self.tokenizer.convert_tokens_to_ids(marker)
            start = max((i + 1 for i, token in enumerate(tokens) if token == boundary), default=len(tokens))
            return self.tokenizer.decode(tokens[start:], skip_special_tokens=True)
        text = self.tokenizer.decode(tokens, skip_special_tokens=True)
        if not marker:
            return text
        _, found, answer = text.rpartition(marker)
        return answer if found else ""

    @torch.no_grad()
    def sample(self, request):
        prompt = request["prompt"]
        limit = getattr(self.model.config.get_text_config(), "max_position_embeddings", None)
        if limit and len(prompt) + request["length"] > limit:
            raise ValueError(f"prompt and generation budget exceed the model context of {limit} tokens")
        ids = torch.tensor([prompt], device=self.input_device)
        base = self.model.get_base_model() if self.mode == "lora" else self.model
        original = base.generation_config
        selected = []
        previous = None

        def record(input_ids, scores):
            # The next call reveals the token sampled from the previous distribution.
            nonlocal previous
            if previous is not None:
                selected.append(previous.log_softmax(-1).gather(1, input_ids[:, -1:]))
            previous = scores
            return scores

        # Training samples the policy itself (temperature 1.0); only evaluation
        # requests other settings. Greedy decoding gives one answer, repeated.
        temperature, top_p = request.get("temperature", 1.0), request.get("top_p", 1.0)
        greedy = temperature == 0
        sampling = {} if greedy else {"top_k": 0, "top_p": top_p, "temperature": temperature}
        # Transformers fills unset sampling settings from the checkpoint config.
        # Score and sample the same policy, independent of its inference defaults.
        base.generation_config = GenerationConfig()
        try:
            generated = self.model.generate(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                logits_processor=[record],
                generation_config=GenerationConfig(
                    do_sample=not greedy,
                    **sampling,
                    eos_token_id=sorted(self.eos) or None,
                    pad_token_id=self.pad,
                    max_new_tokens=request["length"],
                    num_return_sequences=1 if greedy else request["count"],
                ),
            )
        finally:
            base.generation_config = original
        record(generated, None)
        old_logs = torch.cat(selected, dim=1)
        if greedy:
            generated, old_logs = generated.expand(request["count"], -1), old_logs.expand(request["count"], -1)
        samples = generated[:, len(prompt):]
        rollouts = []
        for completion, old in zip(samples.tolist(), old_logs.tolist()):
            end = next((i + 1 for i, token in enumerate(completion) if token in self.eos), None)
            stopped = end is not None
            end = end or len(completion)
            completion = completion[:end]
            rollouts.append({
                "tokens": completion,
                "old": old[:end],
                "text": self.reward_text(completion),
                "stopped": stopped,
            })
        return rollouts

    def score(self, request):
        if self.pending is not None:
            raise ValueError("backward is required before scoring another completion")
        prompt = request["prompt"]
        completion = request["completion"]
        tokens = prompt + completion
        start = len(prompt) - 1
        anchor = None
        if self.use_kl:
            with torch.no_grad():
                if self.reference is None:
                    with self.model.disable_adapter():
                        anchor = self.distribution(self.model, tokens, start)
                else:
                    anchor = self.distribution(self.reference, tokens, start)
        logs = self.scorer(tokens, start)
        ids = torch.tensor(completion, device=logs.device).unsqueeze(-1)
        selected = logs.gather(-1, ids).squeeze(-1)
        kl = None if anchor is None else exact_kl(logs, anchor)
        self.pending = (selected, kl)
        return selected.detach().tolist()

    def backward(self, request):
        if self.pending is None:
            raise ValueError("score is required before backward")
        selected, kl = self.pending
        kl_value = 0.0 if kl is None else kl.item()
        gradient = torch.tensor(request["gradient"], dtype=selected.dtype, device=selected.device)
        loss = (selected * gradient).sum()
        if kl is not None:
            loss = loss + request["kl_scale"] * kl
        loss.backward()
        self.pending = None
        return kl_value

    def step(self, request):
        if self.pending is not None:
            raise ValueError("backward is required before the optimizer step")
        norm = torch.nn.utils.clip_grad_norm_(self.trainable, 1.0, error_if_nonfinite=True)
        if "learning_rate" in request:
            for group in self.optimizer.param_groups:
                group["lr"] = request["learning_rate"]
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        return float(norm)

    def eval_sample(self, request):
        with torch.random.fork_rng(devices=self.cuda_devices):
            torch.default_generator.manual_seed(request["seed"])
            for device in self.cuda_devices:
                torch.cuda.default_generators[device].manual_seed(request["seed"])
            return self.sample(request)

    def reward(self, request):
        result = subprocess.run(
            [request["program"]], input=json.dumps(request["payload"]).encode(),
            stdout=subprocess.PIPE, check=True, timeout=request["reward_timeout_seconds"],
        )
        return json.loads(result.stdout)

    def rank_means(self, request):
        # DDP averages gradients. Dividing each contribution by the mean
        # token count yields a token-weighted gradient over the global batch.
        totals = torch.tensor(request["values"], device=self.device, dtype=torch.float64)
        dist.all_reduce(totals)
        return (totals / self.world).tolist()

    def _publish(self, path, write):
        error = None
        if self.rank == 0:
            try:
                with staged_directory(path) as staging:
                    write(staging)
            except Exception as exc:
                error = f"writing {path}: {exc}"
        if self.world > 1:
            status = [error]
            dist.broadcast_object_list(status, src=0)
            error = status[0]
        if error:
            raise RuntimeError(error)

    def checkpoint(self, request):
        rng = {"cpu": torch.get_rng_state(),
               "cuda": [torch.cuda.get_rng_state(i) for i in self.cuda_devices]}
        streams = [rng]
        if self.world > 1:
            streams = [None] * self.world
            dist.all_gather_object(streams, rng)
        def write(staging):
            names = [name for name, param in self.model.named_parameters() if param.requires_grad]
            weights = (self.model.state_dict() if self.mode == "full" else
                       {name: param.detach() for name, param in self.model.named_parameters() if param.requires_grad})
            torch.save({
                "version": 1, "signature": self.signature, "completed": request["completed"],
                "weights": weights, "names": names, "optimizer": self.optimizer.state_dict(), "rng": streams,
            }, staging / "training.pt")
        self._publish(request["path"], write)

    def restore(self, state):
        names = [name for name, param in self.model.named_parameters() if param.requires_grad]
        if names != state["names"]:
            raise ValueError("checkpoint trainable parameter layout differs from the loaded model")
        if self.mode == "lora" and set(state["weights"]) != set(names):
            raise ValueError("incomplete adapter checkpoint")
        self.model.load_state_dict(state["weights"], strict=self.mode == "full")
        self.optimizer.load_state_dict(state["optimizer"])
        rng = state["rng"][self.rank]
        for device, stream in zip(self.cuda_devices, rng["cuda"], strict=True):
            torch.cuda.set_rng_state(stream, device)
        torch.set_rng_state(rng["cpu"])
        return state["completed"]

    def save(self, request):
        # All ranks evaluate the same exported policy after saving.
        if request["merge"]:
            self.model = self.model.merge_and_unload(safe_merge=True)
            self.mode = "full"

        def write(staging):
            self.model.save_pretrained(staging)
            self.tokenizer.save_pretrained(staging)
        self._publish(request["path"], write)


def main():
    worker = Worker()
    operations = {
        name: getattr(worker, name)
        for name in ("load", "encode", "sample", "score", "backward", "step", "save", "checkpoint", "rank_means", "eval_sample", "reward", "teacher_scores")
    }
    # Keep third-party progress output out of the JSON response stream.
    # Native backends such as Gloo write directly to fd 1.
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    with contextlib.redirect_stdout(sys.stderr):
        for line in sys.stdin:
            try:
                request = json.loads(line)
                if request["op"] == "close":
                    if dist.is_initialized():
                        dist.destroy_process_group()
                    print('{"result":null}', file=protocol, flush=True)
                    return
                result = operations[request["op"]](request)
                response = json.dumps({"result": result}, allow_nan=False)
            except Exception as error:
                traceback.print_exc(file=sys.stderr)
                response = json.dumps({"error": str(error)})
            print(response, file=protocol, flush=True)


if __name__ == "__main__":
    main()
