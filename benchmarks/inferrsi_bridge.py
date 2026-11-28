"""External-command adapter for InferRSI; no inference runtime dependency.

The controller freezes a plan before launching any trials. Only the measure
operation imports torch. Validation rejects missing evidence and mismatched
workloads before running the existing full-model system checks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def digest_file(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def measure(plan, side, plan_path):
    import torch
    import mini_engine
    from benchmarks.benchmark_native_batch import run_mode
    from benchmarks.common import gpu_snapshot, source_metadata
    import dandan_ops
    from mini_engine.runtime import configure_local_cache

    configure_local_cache()
    torch.manual_seed(plan["seed"])
    binary = {"path": dandan_ops.__file__, "sha256": digest_file(dandan_ops.__file__)}
    extra = [__file__, ROOT / "benchmarks/run_inferrsi.py",
             ROOT / "benchmarks/benchmark_native_batch.py"]
    before, gpu_before = source_metadata(extra_files=extra), gpu_snapshot()
    args = SimpleNamespace(**plan["shared"], **plan["sides"][side])
    result = run_mode(args, use_cuda_graph=True)
    after, gpu_after = source_metadata(extra_files=extra), gpu_snapshot()
    if before["source_tree_sha256"] != after["source_tree_sha256"]:
        raise ValueError("engine/adapter source changed during measurement")
    if not result["repeat_output_token_match"]:
        raise ValueError("repeated greedy outputs differ")
    expected = [args.max_new_tokens] * len(args.prompts)
    if any(row["request_output_tokens"] != expected for row in result["samples"]):
        raise ValueError("trial did not emit the fixed output token budget")
    return {"metrics": {"latency_ms": result["median_total_ms"]}, "result": result,
            "requested_configuration": plan["sides"][side],
            "side": side, "plan_sha256": digest_file(plan_path),
            "module_path": str(Path(mini_engine.__file__).resolve()),
            "python": sys.executable, "source": before, "extension": binary,
            "gpu_before": gpu_before, "gpu_after": gpu_after,
            "scope": "Warmed scheduler-driven batch generation; no HTTP or profiler. "
                     "Model loading, tokenization, graph capture, source/device probes and cleanup excluded."}


def check_trial_documents(plan, documents, plan_sha256):
    """Quality gate shared with CPU negative tests; never infer tokens from TPS."""
    signatures, prompts, sources, binaries, modules, backends = set(), set(), set(), set(), set(), set()
    expected_tokens = [plan["shared"]["max_new_tokens"]] * len(plan["shared"]["prompts"])
    for side in ("baseline", "candidate"):
        rows = documents[side]
        if len(rows) != plan["outer_repetitions"]:
            raise ValueError(f"{side}: missing trial evidence")
        for document in rows:
            if document["side"] != side or document["plan_sha256"] != plan_sha256:
                raise ValueError("trial side or frozen plan differs")
            result = document["result"]
            if document["requested_configuration"] != plan["sides"][side] or result["block_size"] != plan["sides"][side]["block_size"]:
                raise ValueError("trial configuration differs")
            if result["graph_batch_sizes"] != plan["sides"][side]["graph_batch_sizes"]:
                raise ValueError("graph bucket configuration differs")
            expected_batch = next(size for size in result["graph_batch_sizes"] if size >= len(expected_tokens))
            if not any(shape["batch_size"] == expected_batch and shape["captured"]
                       for shape in result["captured_graph_shapes"]):
                raise ValueError("expected decode Graph was not captured")
            for key in ("dtype", "model", "max_new_tokens", "prompts", "warmup", "repetitions"):
                if result[key] != plan["shared"][key]:
                    raise ValueError(f"trial {key} differs")
            if result["mode"] != "cuda_graph" or not result["ignore_eos"] or result["prefix_cache"] != "disabled":
                raise ValueError("trial mode, EOS or prefix policy differs")
            if not result["repeat_output_token_match"] or not result["library_files_unchanged_during_run"]:
                raise ValueError("trial failed repeat/source checks")
            if len(result["samples"]) != plan["shared"]["repetitions"]:
                raise ValueError("missing inner samples")
            for sample in result["samples"]:
                if sample["request_output_tokens"] != expected_tokens or any(
                    reason != "length" for reason in sample["request_finish_reasons"]
                ):
                    raise ValueError("output token count or finish reason differs")
                signatures.add(sample["output_token_digest"])
            prompts.add(result["prompt_token_digest"])
            sources.add(document["source"]["source_tree_sha256"])
            binaries.add(document["extension"]["sha256"])
            modules.add(document["module_path"])
            backends.add(json.dumps(result["backends"], sort_keys=True))
    if any(len(values) != 1 for values in (signatures, prompts, sources, binaries, modules, backends)):
        raise ValueError("A/B output, input, source, binary, import path or backend mismatch")
    if next(iter(modules)) != str((ROOT / "mini_engine/__init__.py").resolve()):
        raise ValueError("trial imported another engine checkout")
    return {"cross_trial_output_match": True, "fixed_output_tokens_per_request": expected_tokens,
            "trials": sum(map(len, documents.values())), "output_digest": next(iter(signatures))}


def validate(plan, plan_path, output):
    run_dir = output.parent.parent
    documents = {side: [json.loads(path.read_text(encoding="utf-8"))
                       for path in sorted((run_dir / side).glob("trial-*/result.json"))]
                 for side in ("baseline", "candidate")}
    checks = check_trial_documents(plan, documents, digest_file(plan_path))
    checks["system_validation"] = {}
    for side, config in plan["sides"].items():
        path = output.parent / f"system-{side}.json"
        command = [sys.executable, str(ROOT / "benchmarks/validate_system_extensions.py"),
                   "--model", plan["shared"]["model"], "--dtype", plan["shared"]["dtype"],
                   "--prefill-backend", "cuda", "--linear-backend", "cuda", "--fuse-projections",
                   "--block-size", str(config["block_size"]), "--num-blocks", str(config["num_blocks"]),
                   "--prompt-length", "256", "--max-new-tokens", "16", "--output", str(path)]
        # InferRSI's outer deadline and Windows Job Object also own these children.
        subprocess.run(command, cwd=ROOT, check=True)
        system = json.loads(path.read_text(encoding="utf-8"))
        if not system.get("passed"):
            raise ValueError(f"{side}: full-model system validation failed")
        checks["system_validation"][side] = str(path)
    checks["passed"] = True
    checks["limitations"] = "Fixed greedy cohort and system invariants only; no general task-quality or HTTP performance claim."
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("measure", "validate"))
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--side", choices=("baseline", "candidate"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or Path(os.environ["INFERRSI_RESULT_PATH"])
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    if args.operation == "measure" and args.side is None:
        parser.error("measure requires --side")
    result = measure(plan, args.side, args.plan) if args.operation == "measure" else validate(plan, args.plan, output)
    write_json(output, result)
    print(json.dumps({"output": str(output), "operation": args.operation}, ensure_ascii=True))


if __name__ == "__main__":
    main()
