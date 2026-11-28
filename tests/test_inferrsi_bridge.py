"""Corrupted experiment evidence must never satisfy the quality gate."""
from copy import deepcopy
from pathlib import Path

import pytest

from benchmarks.inferrsi_bridge import ROOT, check_trial_documents


def evidence():
    plan = {"outer_repetitions": 1, "shared": {"model": "model", "dtype": "bf16", "prompts": ["p"],
            "max_new_tokens": 4, "warmup": 2, "repetitions": 1},
            "sides": {"baseline": {"block_size": 16, "num_blocks": 512, "graph_batch_sizes": [1, 2, 4]},
                      "candidate": {"block_size": 256, "num_blocks": 32, "graph_batch_sizes": [1, 2, 4]}}}
    documents = {}
    for side, config in plan["sides"].items():
        documents[side] = [{"side": side, "plan_sha256": "frozen", "requested_configuration": dict(config),
                           "module_path": str((ROOT / "mini_engine/__init__.py").resolve()),
                           "source": {"source_tree_sha256": "source"}, "extension": {"sha256": "binary"},
                           "result": {**plan["shared"], "block_size": config["block_size"],
                                      "graph_batch_sizes": [1, 2, 4],
                                      "captured_graph_shapes": [{"batch_size": 1, "captured": True}],
                                      "mode": "cuda_graph", "ignore_eos": True, "prefix_cache": "disabled",
                                      "repeat_output_token_match": True, "library_files_unchanged_during_run": True,
                                      "prompt_token_digest": "input", "backends": {"decode": "cuda"},
                                      "samples": [{"request_output_tokens": [4], "request_finish_reasons": ["length"],
                                                   "output_token_digest": "same-output"}]}}]
    return plan, documents


def test_complete_evidence_is_accepted():
    plan, documents = evidence()
    assert check_trial_documents(plan, documents, "frozen")["cross_trial_output_match"]


@pytest.mark.parametrize("corruption", ["missing_trial", "different_output", "wrong_token_count", "early_eos",
                                       "different_plan", "different_binary", "different_input", "wrong_import",
                                       "changed_capacity", "different_dtype", "missing_sample", "missing_graph"])
def test_quality_gate_rejects_corrupted_evidence(corruption):
    plan, original = evidence()
    documents = deepcopy(original)
    candidate = documents["candidate"][0]
    result = candidate["result"]
    sample = result["samples"][0]
    if corruption == "missing_trial":
        documents["candidate"] = []
    elif corruption == "different_output":
        sample["output_token_digest"] = "different"
    elif corruption == "wrong_token_count":
        sample["request_output_tokens"] = [3]
    elif corruption == "early_eos":
        sample["request_finish_reasons"] = ["stop"]
    elif corruption == "different_plan":
        candidate["plan_sha256"] = "changed"
    elif corruption == "different_binary":
        candidate["extension"]["sha256"] = "different"
    elif corruption == "different_input":
        result["prompt_token_digest"] = "different"
    elif corruption == "wrong_import":
        candidate["module_path"] = str(Path("other_checkout/mini_engine/__init__.py").resolve())
    elif corruption == "changed_capacity":
        candidate["requested_configuration"]["num_blocks"] += 1
    elif corruption == "different_dtype":
        result["dtype"] = "fp16"
    elif corruption == "missing_sample":
        result["samples"] = []
    elif corruption == "missing_graph":
        result["captured_graph_shapes"] = []
    with pytest.raises(ValueError):
        check_trial_documents(plan, documents, "frozen")
