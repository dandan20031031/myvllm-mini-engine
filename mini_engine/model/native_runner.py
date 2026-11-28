"""Single-request native generation; cache ownership is released on all exits."""

import json
from pathlib import Path
import time

import torch

from ..cache import BlockManager
from ..ops import require_dandan_capability, resolve_ops, validate_dandan_runtime
from .native_qwen3 import NativeQwen3
from .outputs import IncrementalGenerationResult


def _decode_bucket_sizes(capacity):
    sizes = [1]
    while sizes[-1] < capacity:
        sizes.append(min(2 * sizes[-1], capacity))
    return sizes


class NativeQwen3Runner:
    def __init__(self, model, tokenizer, *, num_blocks=256, block_size=16, enable_thinking=False, eos_token_ids=None,
                 sampling_backend="torch", use_cuda_graph=False):
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.enable_thinking = enable_thinking
        self.block_manager = BlockManager(num_blocks, block_size)
        self.cache = model.create_cache(num_blocks, block_size)
        self.eos_token_ids = eos_token_ids
        self._busy = False
        self._closed = False
        # Test doubles may not carry an ops object; they still use dandan_ops.
        self.ops = getattr(model, "ops", None) or resolve_ops()
        if sampling_backend not in {"torch", "cuda"}:
            raise ValueError("sampling backend must be torch or cuda")
        self.sampling_backend = sampling_backend
        self.use_cuda_graph = bool(use_cuda_graph)
        self.chat_graph_manager = None
        self._chat_graph_padding = None
        self._chat_graph_capture_count = 0
        self._chat_graph_capture_ms = 0.0

    @classmethod
    def from_pretrained(cls, path, *, device="cuda", dtype=torch.bfloat16,
                        num_blocks=256, block_size=16, enable_thinking=False, local_files_only=False,
                        quantization=None, fuse_projections=False, quant_backend="reference", sampling_backend="torch",
                        use_cuda_graph=False, ops_backend="auto"):
        from ..runtime import configure_local_cache
        configure_local_cache()
        if sampling_backend not in {"torch", "cuda"}:
            raise ValueError("sampling backend must be torch or cuda")
        if quant_backend not in {"reference", "dandan"}:
            raise ValueError("quant backend must be reference or dandan")
        if quantization is not None:
            raise ValueError("quantization is not implemented in the engine; "
                             "weight quantization belongs to dandan_ops")
        resolve_ops(ops_backend)  # Import/validate the library before loading weights.
        validate_dandan_runtime(device, dtype)
        require_dandan_capability("prefill")
        require_dandan_capability("varlen")
        require_dandan_capability("decode")
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=local_files_only)
        reference = AutoModelForCausalLM.from_pretrained(
            path, torch_dtype=dtype, local_files_only=local_files_only,
        ).to(device).eval()
        native = NativeQwen3.from_hf_model(reference, ops_backend="dandan",
                                          sampling_backend=sampling_backend)
        if native.config.head_dim not in (64, 128, 256):
            raise ValueError("dandan attention requires head_dim 64, 128 or 256")
        if fuse_projections:
            native.enable_projection_fusion()
        stop_ids = reference.generation_config.eos_token_id
        del reference
        return cls(native, tokenizer, num_blocks=num_blocks, block_size=block_size,
                   enable_thinking=enable_thinking, eos_token_ids=stop_ids, sampling_backend=sampling_backend,
                   use_cuda_graph=use_cuda_graph)

    def _validate_chat_graph(self, temperature):
        if self.cache.device.type != "cuda":
            raise ValueError("CUDA Graph requires a CUDA device")
        if temperature != 0:
            raise ValueError("single-request CUDA Graph currently supports greedy sampling only")

    def _create_chat_graph_manager(self, block_buckets):
        from ..engine import DecodeGraphManager

        return DecodeGraphManager(
            self.model, self.cache, batch_sizes=(1,), block_buckets=block_buckets,
            capture_sampling=True, sampling_backend=self.sampling_backend)

    def _replay_chat_bucket(self, bucket, token, position, blocks):
        return bucket.replay_metadata([token], [position], [blocks], sample=True)

    def _chat_bucket(self, width):
        if self.chat_graph_manager is None:
            # One private page suffices: every capture/padding slot uses
            # position zero. It remains owned until close(), separate from
            # every live prompt, even when another bucket is captured later.
            padding = self.block_manager.allocate(
                "__chat_graph_padding__", self.block_manager.block_size)
            try:
                self.chat_graph_manager = self._create_chat_graph_manager(
                    _decode_bucket_sizes(self.block_manager.num_blocks))
            except BaseException:
                self.block_manager.release("__chat_graph_padding__")
                raise
            self._chat_graph_padding = padding
        bucket = self.chat_graph_manager.get(1, width, padding_block_ids=self._chat_graph_padding)
        if not bucket.captured:
            started = time.perf_counter()
            bucket.capture()
            self._sync()
            self._chat_graph_capture_ms = (time.perf_counter() - started) * 1000
            self._chat_graph_capture_count += 1
        return bucket

    def chat_graph_status(self):
        manager = self.chat_graph_manager
        return {
            "capture_count": self._chat_graph_capture_count,
            "last_capture_ms": self._chat_graph_capture_ms,
            "captured_buckets": [] if manager is None else [
                {"batch_size": shape.batch_size, "max_blocks": shape.max_blocks,
                 **({"replays": bucket.replay_count} if hasattr(bucket, "replay_count") else {})}
                for shape, bucket in manager.buckets.items() if bucket.captured],
            "scratch_pages": len(self._chat_graph_padding or []),
            "sampling_captured": manager is not None and manager.capture_sampling,
        }

    def close(self):
        """Release chat graph buffers and its private scratch page; idempotent."""
        if self._busy:
            raise RuntimeError("cannot close an active native runner")
        if self.chat_graph_manager is not None:
            self._sync()
            for bucket in self.chat_graph_manager.buckets.values():
                if callable(getattr(bucket, "retire", None)):
                    bucket.retire()
            self.chat_graph_manager = None
        self.block_manager.release("__chat_graph_padding__")
        self._chat_graph_padding = None

    def _sync(self):
        if self.cache.device.type == "cuda":
            torch.cuda.synchronize(self.cache.device)

    def _prepare_request(self):
        """Prepare model-specific request state after reserving its pages."""

    def _decode_eager(self, token, token_id, blocks, position):
        return self.model(token, self.cache, blocks, position=position)

    def _ensure_generation_ready(self):
        if self._busy:
            raise RuntimeError("native runner currently supports one active request")
        if self._closed:
            raise RuntimeError("native runner is closed")

    @torch.inference_mode()
    def generate_incremental(self, prompt=None, max_new_tokens=128, *, temperature=0.0, top_k=0, top_p=1.0,
                             messages=None, use_cuda_graph=None, raw_prompt=False):
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        self._ensure_generation_ready()
        graph_enabled = self.use_cuda_graph if use_cuda_graph is None else bool(use_cuda_graph)
        if graph_enabled:
            self._validate_chat_graph(temperature)
        if raw_prompt:
            if messages is not None or prompt is None:
                raise ValueError("raw_prompt requires a plain prompt")
            ids = self.tokenizer(prompt, add_special_tokens=False, return_tensors="pt").input_ids[0]
        else:
            if messages is None:
                if prompt is None:
                    raise ValueError("prompt or messages is required")
                messages = [{"role": "user", "content": prompt}]
            ids = self.tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True,
                enable_thinking=self.enable_thinking, return_tensors="pt", return_dict=False,
            )[0]
        if not ids.numel():
            raise ValueError("prompt must encode at least one token")
        if not callable(getattr(self.model, "forward_prefill_batch", None)):
            ids = ids.to(self.cache.device)
        required = ids.numel() + max_new_tokens - 1
        if required > self.model.config.max_position_embeddings:
            raise ValueError("prompt and output budget exceed context limit")
        scratch_needed = int(graph_enabled and max_new_tokens > 1 and self._chat_graph_padding is None)
        if self.block_manager.blocks_required(required) + scratch_needed > self.block_manager.free_blocks:
            raise MemoryError("prompt and output budget exceed KV cache capacity")
        eos = self.eos_token_ids
        if eos is None:
            eos = self.tokenizer.eos_token_id
        eos = {eos} if isinstance(eos, int) else set(eos or [])
        self._busy = True
        generated, first = [], None
        try:
            # A single request already checks its entire budget. Reserving it
            # once also keeps its table stable across all decode page boundaries.
            blocks = self.block_manager.allocate("single", required)
            self._prepare_request()
            self._sync()
            start = time.perf_counter()
            if callable(getattr(self.model, "forward_prefill_batch", None)):
                logits = self.model(ids, self.cache, blocks, logits_rows=[ids.numel() - 1])
            else:
                logits = self.model(ids, self.cache, blocks)[-1:]
            position = ids.numel()
            reason = "length"
            bucket, next_token = None, None
            for index in range(max_new_tokens):
                token = (next_token if next_token is not None else
                         self.ops.sample(logits, temperature, top_k, top_p))
                token_id = int(token.item())
                # item() already waits for this token. A device-wide sync here
                # redundantly stalls unrelated work on every emitted token.
                emitted = time.perf_counter()
                if first is None:
                    first = emitted
                generated.append(token_id)
                if token_id in eos:
                    reason = "stop"
                    break
                if index + 1 == max_new_tokens:
                    break
                if graph_enabled:
                    if bucket is None:
                        bucket = self._chat_bucket(len(blocks))
                    next_token = self._replay_chat_bucket(bucket, token_id, position, blocks)
                else:
                    logits = self._decode_eager(token, token_id, blocks, position)
                position += 1
            end = emitted
            return IncrementalGenerationResult(
                text=self.tokenizer.decode(generated, skip_special_tokens=True),
                token_ids=generated, finish_reason=reason,
                ttft_ms=(first - start) * 1000,
                tpot_ms=(end - first) * 1000 / (len(generated) - 1) if len(generated) > 1 else 0.0,
                total_latency_ms=(end - start) * 1000,
            )
        finally:
            self.block_manager.release("single")
            self._busy = False

    def generate(self, prompt, max_new_tokens=128, **kwargs):
        return self.generate_incremental(prompt, max_new_tokens, **kwargs).text

    def chat(self, messages, max_new_tokens=128, **kwargs):
        """Generate one assistant turn from a Qwen chat-template message list."""
        result = self.generate_incremental(None, max_new_tokens, messages=list(messages), **kwargs)
        return result.text

    def generate_speculative(self, prompt=None, max_new_tokens=128, **kwargs):
        """Greedy prompt-lookup drafting with target verification and KV rollback."""
        from ..speculative import generate_speculative
        return generate_speculative(self, prompt, max_new_tokens, **kwargs)

    def create_batch_runtime(self, *, max_prefix_entries=128, graph_manager=None,
                             graph_padding_block_ids=None, graph_padding_blocks=0,
                             use_cuda_graph=False, graph_batch_sizes=(1, 2, 4, 8),
                             graph_block_buckets=(16, 32, 64), prefill_chunk_size=None,
                             max_num_batched_tokens=4096, enable_prefix_cache=True):
        """Create a closeable batch session over this runner's model/cache.

        Call ``runtime.close()`` before reusing the runner's KV allocator.
        Explicitly supplied graph managers and padding pages are borrowed.
        """
        from ..cache import PrefixCache
        from ..engine import NativeBatchRuntime
        from ..engine.scheduler import Scheduler

        scheduler = Scheduler(self.block_manager, max_num_batched_tokens=max_num_batched_tokens,
                              prefill_chunk_size=prefill_chunk_size)
        prefix = PrefixCache(self.block_manager, max_entries=max_prefix_entries)
        owns_graph_manager = use_cuda_graph and graph_manager is None
        graph_padding_owner = None
        if owns_graph_manager:
            from ..engine import DecodeGraphManager
            graph_manager = DecodeGraphManager(
                self.model, self.cache,
                batch_sizes=graph_batch_sizes,
                block_buckets=graph_block_buckets,
                capture_sampling=True, sampling_backend=self.sampling_backend,
            )
        try:
            if graph_manager is not None and graph_padding_block_ids is None:
                if graph_padding_blocks <= 0:
                    graph_padding_blocks = max(getattr(graph_manager, "batch_sizes", graph_manager.block_buckets))
                padding_owner = f"__graph_padding__:{id(scheduler)}"
                graph_padding_block_ids = self.block_manager.allocate(
                    # BlockManager.allocate receives tokens; graph scratch
                    # capacity is expressed in physical pages.
                    padding_owner, graph_padding_blocks * self.block_manager.block_size
                )
                graph_padding_owner = padding_owner
            runtime = NativeBatchRuntime(
                self.model, scheduler, self.cache,
                prefix_cache=prefix, eos_token_ids=self.eos_token_ids,
                graph_manager=graph_manager,
                prefill_chunk_size=prefill_chunk_size, enable_prefix_cache=enable_prefix_cache,
                sampling_backend=self.sampling_backend, owns_graph_manager=owns_graph_manager,
                graph_padding_owner=graph_padding_owner,
            )
            runtime.graph_padding_block_ids = graph_padding_block_ids
            return runtime
        except BaseException:
            prefix.clear()
            if owns_graph_manager:
                graph_manager.buckets.clear()
            if graph_padding_owner is not None:
                self.block_manager.release(graph_padding_owner)
            raise


class NativeQwen36Runner(NativeQwen3Runner):
    """Runner for a local GPTQ checkpoint with optional bucketed decode."""

    def __init__(self, model, tokenizer, **kwargs):
        super().__init__(model, tokenizer, **kwargs)
        self._batch_runtime = None
        self._mtp_graph_manager = None
        self._mtp_graph_padding = None

    @classmethod
    def from_pretrained(cls, path, *, device="cuda", dtype=torch.bfloat16, num_blocks=256,
                        block_size=16, enable_thinking=False, sampling_backend="torch",
                        expert_slots=512, group_size=128, profile_experts=False, ops_backend="auto",
                        staging_batch_size=16, enable_mtp=False, use_cuda_graph=False,
                        resident_expert_layers=(), overlap_expert_decode=False):
        from transformers import AutoTokenizer

        from .load_qwen36 import load_qwen36_gptq

        path = Path(path)
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        stop_ids = None
        generation_config = path / "generation_config.json"
        if generation_config.is_file():
            stop_ids = json.loads(generation_config.read_text(encoding="utf-8")).get("eos_token_id")
        model, manager = load_qwen36_gptq(
            path, device=device, dtype=dtype, expert_slots=expert_slots, group_size=group_size,
            ops_backend=ops_backend, profile_experts=profile_experts, staging_batch_size=staging_batch_size,
            enable_mtp=enable_mtp, resident_expert_layers=resident_expert_layers,
            overlap_expert_decode=overlap_expert_decode,
        )
        try:
            return cls(model, tokenizer, num_blocks=num_blocks, block_size=block_size,
                       enable_thinking=enable_thinking, sampling_backend=sampling_backend,
                       eos_token_ids=stop_ids, use_cuda_graph=use_cuda_graph)
        except BaseException:
            manager.close()
            raise

    def _prepare_request(self):
        self.cache.reset([0])

    def _ensure_generation_ready(self):
        super()._ensure_generation_ready()
        if self._batch_runtime is not None and not self._batch_runtime.closed:
            raise RuntimeError("close the active hybrid batch runtime before reusing the runner")

    def _decode_eager(self, token, token_id, blocks, position):
        return self.model(torch.tensor([token_id], dtype=torch.long), self.cache, blocks,
                          position=position)

    def _create_chat_graph_manager(self, block_buckets):
        from ..engine.hybrid_cuda_graph import HybridDecodeGraphManager

        return HybridDecodeGraphManager(self.model, self.cache, batch_sizes=(1,), block_buckets=block_buckets)

    def _replay_chat_bucket(self, bucket, token, position, blocks):
        return bucket.replay_metadata([token], [position], [blocks], state_slots=(0,), sample=True)

    def _mtp_verification_bucket(self, width):
        from ..engine.hybrid_cuda_graph import HybridDecodeGraphManager

        if self._mtp_graph_manager is None:
            sizes = _decode_bucket_sizes(self.block_manager.num_blocks)
            padding = self.block_manager.allocate("__mtp_graph_padding__", 2 * self.block_manager.block_size)
            try:
                self._mtp_graph_manager = HybridDecodeGraphManager(
                    self.model, self.cache, batch_sizes=(2,), block_buckets=sizes, verify_mtp=True)
            except BaseException:
                self.block_manager.release("__mtp_graph_padding__")
                raise
            self._mtp_graph_padding = padding
        bucket = self._mtp_graph_manager.get(2, width, padding_block_ids=self._mtp_graph_padding)
        if not bucket.captured:
            started = time.perf_counter()
            bucket.capture()
            self._sync()
            bucket.capture_ms = (time.perf_counter() - started) * 1000
        return bucket

    def chat_graph_status(self):
        status = super().chat_graph_status()
        if self._mtp_graph_manager is not None:
            status["mtp_verification"] = [
                {"max_blocks": shape.max_blocks, "replays": bucket.replay_count, "capture_ms": bucket.capture_ms}
                for shape, bucket in self._mtp_graph_manager.buckets.items() if bucket.captured
            ]
        return status

    def generate_speculative(self, prompt=None, max_new_tokens=128, *, max_draft_tokens=1,
                             use_cuda_graph=None, **kwargs):
        """Greedy MTP with one lookahead and rollback of the hybrid state."""
        from ..speculative import generate_speculative

        self._ensure_generation_ready()
        if self.model.mtp is None:
            raise ValueError("load the Qwen3.6 checkpoint with enable_mtp=True")
        return generate_speculative(self, prompt, max_new_tokens, max_draft_tokens=max_draft_tokens,
                                    mtp=self.model.mtp,
                                    use_cuda_graph=self.use_cuda_graph if use_cuda_graph is None else use_cuda_graph,
                                    **kwargs)

    def create_batch_runtime(self, *, num_state_slots=2, prefill_chunk_size=None,
                             max_num_batched_tokens=4096, enable_prefix_cache=False,
                             use_cuda_graph=False, graph_batch_sizes=None, graph_block_buckets=None):
        """Create a session with independent KV and GDN slot budgets."""
        from ..cache.manager import HybridCacheManager
        from ..engine import NativeBatchRuntime, Scheduler

        self._ensure_generation_ready()
        if enable_prefix_cache:
            raise ValueError("Qwen3.6 hybrid batching does not support prefix caching")
        blocks = BlockManager(self.block_manager.num_blocks, self.block_manager.block_size)
        cache = self.model.create_cache(blocks.num_blocks, blocks.block_size, num_state_slots=num_state_slots)
        scheduler = Scheduler(HybridCacheManager(blocks, cache),
                              max_num_batched_tokens=max_num_batched_tokens,
                              prefill_chunk_size=prefill_chunk_size)
        graph_manager = padding = owner = None
        if use_cuda_graph:
            from ..engine.hybrid_cuda_graph import HybridDecodeGraphManager

            sizes = tuple(graph_batch_sizes) if graph_batch_sizes is not None else _decode_bucket_sizes(num_state_slots)
            if not sizes or any(type(size) is not int or size <= 0 for size in sizes):
                raise ValueError("graph_batch_sizes must contain positive integers")
            scratch_pages = max(sizes)
            available = blocks.num_blocks - scratch_pages
            if available <= 0:
                raise ValueError("hybrid CUDA Graph requires one scratch page per graph row and free request pages")
            widths = _decode_bucket_sizes(available) if graph_block_buckets is None else graph_block_buckets
            graph_manager = HybridDecodeGraphManager(self.model, cache, batch_sizes=sizes, block_buckets=widths)
            owner = "__hybrid_graph_padding__"
            padding = blocks.allocate(owner, scratch_pages * blocks.block_size)
        eos = self.eos_token_ids if self.eos_token_ids is not None else self.tokenizer.eos_token_id
        self._batch_runtime = NativeBatchRuntime(
            self.model, scheduler, cache, eos_token_ids=eos,
            sampling_backend=self.sampling_backend, enable_prefix_cache=False,
            graph_manager=graph_manager, owns_graph_manager=use_cuda_graph, graph_padding_owner=owner,
        )
        self._batch_runtime.graph_padding_block_ids = padding
        return self._batch_runtime

    def close(self):
        if self._busy:
            raise RuntimeError("cannot close an active native runner")
        if self._closed:
            return
        if self._batch_runtime is not None:
            self._batch_runtime.close()
            self._batch_runtime = None
        if self._mtp_graph_manager is not None:
            self._sync()
            for bucket in self._mtp_graph_manager.buckets.values():
                bucket.retire()
            self._mtp_graph_manager = self._mtp_graph_padding = None
            self.block_manager.release("__mtp_graph_padding__")
        super().close()
        if self.model.expert_manager is not None:
            self.model.expert_manager.close()
        self.cache = None
        self.model = None
        self._closed = True
