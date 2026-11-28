"""Compare expert slot budgets on one local Qwen3.6 GPTQ checkpoint."""

import argparse
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import torch

from mini_engine.engine import GenerationRequest
from mini_engine.model import NativeQwen36Runner
from mini_engine.ops import dependency_report


def measure(runner, prompt, output_tokens):
    manager = runner.model.expert_manager
    prompt_tokens = len(runner.tokenizer.encode(prompt, add_special_tokens=False))
    manager.reset_stats()
    torch.cuda.reset_peak_memory_stats(manager.device)
    result = runner.generate_incremental(prompt, output_tokens, raw_prompt=True)
    stats = manager.stats()
    total_lookups = stats["hits"] + stats["misses"]
    return {
        "prompt_tokens": prompt_tokens,
        "output_tokens": len(result.token_ids),
        "token_ids": result.token_ids,
        "ttft_ms": result.ttft_ms,
        "tpot_ms": result.tpot_ms,
        "total_latency_ms": result.total_latency_ms,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(manager.device),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(manager.device),
        "expert_hit_rate": stats["hits"] / total_lookups if total_lookups else 0.0,
        "experts": stats,
    }


def measure_batch(runner, prompts, output_tokens, chunk_size):
    manager = runner.model.expert_manager
    manager.clear_residency()
    runner.generate_incremental("Hello", 4, raw_prompt=True)
    runtime = runner.create_batch_runtime(num_state_slots=len(prompts), prefill_chunk_size=chunk_size)
    requests = [GenerationRequest(str(index), runner.tokenizer.encode(prompt, add_special_tokens=False),
                                  max_new_tokens=output_tokens)
                for index, prompt in enumerate(prompts)]
    emissions = {request.request_id: [] for request in requests}
    decode_widths = []
    try:
        manager.reset_stats()
        torch.cuda.reset_peak_memory_stats(manager.device)
        started = perf_counter()
        for request in requests:
            runtime.scheduler.add_request(request)
        while runtime.scheduler.running or runtime.scheduler.waiting:
            decoding = {request.request_id for request in runtime.scheduler.running.values()
                        if request.output_token_ids}
            emitted = runtime.step()
            elapsed_ms = (perf_counter() - started) * 1_000
            decode_widths.append(len(decoding.intersection(emitted)))
            for request_id in emitted:
                emissions[request_id].append(elapsed_ms)
        samples = []
        for request in requests:
            times = emissions[request.request_id]
            samples.append({
                "prompt_tokens": request.prompt_len, "token_ids": request.output_token_ids,
                "ttft_ms": times[0],
                "tpot_ms": (times[-1] - times[0]) / (len(times) - 1) if len(times) > 1 else 0.0,
            })
        last_ms = max(times[-1] for times in emissions.values())
        return {
            "batch_size": len(prompts), "prefill_chunk_size": chunk_size, "requests": samples,
            "max_decode_batch": max(decode_widths),
            "tokens_per_s": sum(len(times) for times in emissions.values()) * 1_000 / last_ms,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(manager.device),
            "experts": manager.stats(),
        }
    finally:
        runtime.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--expert-slots", type=int, nargs="+", default=[512, 1024, 2048])
    parser.add_argument("--staging-batch-size", type=int, nargs="+", default=[16])
    parser.add_argument("--batch-sizes", nargs="+", type=int, choices=(1, 2, 4), default=[])
    parser.add_argument("--prefill-chunk-size", type=int, default=2)
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--long-prompt-tokens", type=int, default=0,
                        help="also test this context length using the last slot budget")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    sizes = args.expert_slots + args.staging_batch_size + [args.prefill_chunk_size]
    if min(sizes) <= 0 or args.max_new_tokens <= 0 or args.long_prompt_tokens < 0:
        parser.error("slot budgets and output tokens must be positive, and long prompt length nonnegative")
    report = {
        "model": args.model.name,
        "device": torch.cuda.get_device_name(),
        "dandan_ops": dependency_report(),
        "prompt": args.prompt,
        "warmup": {"prompt": "Hello", "output_token_budget": 4, "raw_prompt": True},
        "workload": {"raw_prompt": True, "output_token_budget": args.max_new_tokens, "kv_block_size": 16,
                     "kv_num_blocks": 256, "requests": 1},
        "timing": "Host and CUDA event durations may overlap. Routing metadata includes dispatch and host readback.",
        "samples": [],
    }
    configs = list(product(args.expert_slots, args.staging_batch_size))
    for index, (slots, staging) in enumerate(configs):
        print(f"Running {slots} expert slots with staging batches of {staging}", flush=True)
        started = perf_counter()
        runner = NativeQwen36Runner.from_pretrained(
            args.model, expert_slots=slots, profile_experts=True, staging_batch_size=staging,
        )
        try:
            load_s = perf_counter() - started
            runner.generate_incremental("Hello", 4, raw_prompt=True)
            sample = measure(runner, args.prompt, args.max_new_tokens)
            sample["load_s"] = load_s
            report["samples"].append(sample)
            print(f"{slots} slots, TPOT {sample['tpot_ms']:.2f} ms, hit rate {sample['expert_hit_rate']:.1%}", flush=True)
            if index == len(configs) - 1 and args.long_prompt_tokens:
                seed = "The town library opened in 1920. It preserves local history and lends books to residents. "
                ids = runner.tokenizer.encode(seed * args.long_prompt_tokens, add_special_tokens=False)
                prompt = runner.tokenizer.decode(ids[:args.long_prompt_tokens])
                print(f"Running long context with {slots} expert slots", flush=True)
                report["long_context"] = measure(runner, prompt, 4)
            if index == len(configs) - 1 and args.batch_sizes:
                prompts = [args.prompt, "Water freezes at", "A triangle has",
                           "The largest planet in our solar system is"]
                report["batch_prompts"] = prompts
                report["batch_timing"] = "Requests arrive together. Emissions are timed at the end of each scheduler tick."
                report["continuous_batch"] = []
                for size in args.batch_sizes:
                    sample = measure_batch(runner, prompts[:size], args.max_new_tokens, args.prefill_chunk_size)
                    report["continuous_batch"].append(sample)
                    print(f"B={size}, {sample['tokens_per_s']:.2f} tokens/s, "
                          f"max decode batch {sample['max_decode_batch']}", flush=True)
        finally:
            runner.close()
            torch.cuda.empty_cache()
    report["same_token_ids"] = all(
        sample["token_ids"] == report["samples"][0]["token_ids"] for sample in report["samples"]
    )
    output = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output is not None:
        args.output.write_text(output, encoding="utf-8")
    else:
        print(output, end="")
    if not report["same_token_ids"]:
        raise SystemExit("expert slot budgets generated different token IDs")


if __name__ == "__main__":
    main()
