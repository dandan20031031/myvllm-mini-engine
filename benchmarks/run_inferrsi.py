"""Freeze and run a bounded KV-page configuration experiment using InferRSI.

Run with the independent InferRSI environment; child commands use --engine-python.
The Python harness accepts a custom repo type without altering the upstream CLI.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.inferrsi_bridge import digest_file, write_json


def model_identity(model):
    names = {"config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
             "special_tokens_map.json", "vocab.json", "merges.txt"}
    files = [path for path in model.iterdir() if path.name in names or path.suffix == ".safetensors"
             or path.name.endswith(".safetensors.index.json")]
    if not any(path.suffix == ".safetensors" for path in files):
        raise ValueError("complete local safetensors model required")
    return {path.name: digest_file(path) for path in sorted(files)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine-python", type=Path, default=ROOT / ".venv/Scripts/python.exe")
    parser.add_argument("--model", type=Path, default=ROOT / "models/Qwen3-0.6B")
    parser.add_argument("--experiment", choices=("page_size", "graph_bucket"), default="page_size")
    parser.add_argument("--baseline-block-size", type=int, default=16)
    parser.add_argument("--candidate-block-size", type=int, default=256)
    parser.add_argument("--kv-token-capacity", type=int, default=8192)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--inner-repetitions", type=int, default=5)
    parser.add_argument("--min-improvement-pct", type=float, required=True)
    parser.add_argument("--max-minutes", type=float, default=20)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "build/inferrsi")
    args = parser.parse_args()
    from inferrsi.harness.runner import run_experiment
    from inferrsi.infra.commands import probe_command
    from inferrsi.infra.platforms import inspect_device
    from inferrsi.infra.targets import repository_identity
    from inferrsi.runspec import RunSpec

    for size in (args.baseline_block_size, args.candidate_block_size):
        if size <= 0 or args.kv_token_capacity % size or args.kv_token_capacity // size < 24:
            parser.error("KV capacity must divide each page size and leave >=24 physical pages")
    if min(args.repetitions, args.inner_repetitions) <= 0:
        parser.error("repetition counts must be positive")
    python, model = args.engine_python.resolve(), args.model.resolve()
    if not python.is_file() or not model.is_dir():
        parser.error("engine Python and local model must exist")
    root = args.output_dir.resolve() / datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d-%H%M%S-%f")
    root.mkdir(parents=True, exist_ok=False)
    plan_path = root / "plan.json"
    plan = {
        "hypothesis": ("An exact batch=3 decode Graph avoids one padded compute row." if args.experiment == "graph_bucket"
                       else "Larger KV pages reduce block-table/metadata overhead in warmed batch generation."),
        "experiment": args.experiment,
        "experiment_kind": "configuration only; existing engine implementation",
        "seed": 28, "outer_repetitions": args.repetitions,
        "shared": {"model": str(model), "device": "cuda", "dtype": "bf16",
                   "local_files_only": True,
                   "fuse_projections": True, "quantization": "none", "quant_backend": "reference",
                   "quant_group_size": 128, "prefix_cache": "disabled", "ignore_eos": True,
                   "prompts": ["Explain KV Cache in one sentence.",
                               "Explain continuous batching in one sentence.",
                               "Explain CUDA Graph in one sentence."],
                   "max_new_tokens": 64, "warmup": 2, "repetitions": args.inner_repetitions},
        "sides": {side: {"block_size": size, "num_blocks": args.kv_token_capacity // size,
                         "graph_batch_sizes": [1, 2, 4, 8, 16]}
                  for side, size in (("baseline", args.baseline_block_size), ("candidate", args.candidate_block_size))},
        "kv_token_capacity": args.kv_token_capacity,
        "gate": {"min_improvement_pct": args.min_improvement_pct,
                 "quality": "All measured output digests and actual token counts match; full-model chunk/prefix/batch eager-Graph invariants pass on both configs.",
                 "claim_scope": "Local warmed scheduler-driven batch generation; statistical significance and HTTP service performance not established."},
        "model_files_sha256": model_identity(model),
        "adapter_sha256": {name: digest_file(ROOT / "benchmarks" / name)
                           for name in ("run_inferrsi.py", "inferrsi_bridge.py")},
        "inferrsi": {"version": importlib.metadata.version("inferrsi"), "module": __import__("inferrsi").__file__},
    }
    if args.experiment == "graph_bucket":
        plan["sides"]["candidate"] = {**plan["sides"]["baseline"], "graph_batch_sizes": [1, 2, 3, 4, 8, 16]}
    upstream = ROOT / "build/tools/InferRSI"
    if (upstream / ".git").exists():
        plan["inferrsi"]["source_commit"] = subprocess.check_output(
            ["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    write_json(plan_path, plan)
    bridge = str(ROOT / "benchmarks/inferrsi_bridge.py")
    def command(side):
        return (str(python), bridge, "measure", "--plan", str(plan_path), "--side", side, "--output", "{result}")
    spec = RunSpec(repo=str(ROOT), repo_type="mini_engine", backend="cuda", device_ids=("0",),
                   scenario="qwen3.batch_generation." + args.experiment, mode="config", executor="local",
                   baseline_command=command("baseline"), candidate_command=command("candidate"),
                   validation_command=(str(python), bridge, "validate", "--plan", str(plan_path), "--output", "{result}"),
                   metric_key="metrics.latency_ms", metric_unit="ms", comparison_scope="warmed_batch_generation",
                   direction="minimize", repetitions=args.repetitions, min_improvement_pct=args.min_improvement_pct,
                   max_minutes=args.max_minutes, model=str(model),
                   model_revision=hashlib.sha256(json.dumps(plan["model_files_sha256"], sort_keys=True).encode()).hexdigest(),
                   workload_id=digest_file(plan_path), agent="manual", output_dir=str(root / "runs"))
    device = inspect_device("cuda", device_ids=("0",), device_model="", command=probe_command)
    if device["status"] != "available" or not device.get("selection_verified"):
        raise RuntimeError("requested CUDA device could not be inspected")
    environment = {"host": {"platform": platform.platform()}, "device": device,
                   "repository": repository_identity(ROOT), "repository_pack": {"repo_type": "mini_engine", "adapter": bridge},
                   "target_python": {"executable": str(python)}, "plan": str(plan_path),
                   "inferrsi": plan["inferrsi"], "compatibility": "validated only by the recorded trial/quality commands"}
    write_json(root / "runspec.json", spec.to_dict())
    # Archive exact dirty source/adapter bytes outside the Git snapshot surface.
    subprocess.run(["git", "archive", "--format=tar", "-o", str(root / "tracked-head.tar"), "HEAD"], cwd=ROOT, check=True)
    with (root / "tracked-changes.patch").open("wb") as stream:
        subprocess.run(["git", "diff", "--binary", "HEAD"], cwd=ROOT, stdout=stream, check=True)
    for name in plan["adapter_sha256"]:
        destination = root / "adapter" / name
        destination.parent.mkdir(exist_ok=True)
        destination.write_bytes((ROOT / "benchmarks" / name).read_bytes())
    print(json.dumps({"plan": str(plan_path), "execution": "starting"}), flush=True)
    run_dir = run_experiment(spec, environment)
    evaluation = json.loads((run_dir / "evaluation.json").read_text(encoding="utf-8"))
    model_unchanged = model_identity(model) == plan["model_files_sha256"]
    receipt = {"run_dir": str(run_dir), "report": str(run_dir / "report.html"),
               "model_files_unchanged": model_unchanged, "evaluation": evaluation,
               "scope": plan["gate"]["claim_scope"]}
    if not model_unchanged:
        receipt["campaign_verdict"] = "INCONCLUSIVE"
        receipt["reason"] = "Model files changed; do not accept the harness verdict."
    else:
        receipt["campaign_verdict"] = evaluation["verdict"]
    write_json(root / "receipt.json", receipt)
    print(json.dumps(receipt, ensure_ascii=True, indent=2))
    return {"PASS": 0, "FAIL": 1, "INCONCLUSIVE": 2}[receipt["campaign_verdict"]]


if __name__ == "__main__":
    raise SystemExit(main())
