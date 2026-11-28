"""Shared metadata preserves evidence scope and source fingerprints."""

import hashlib
from pathlib import Path

from benchmarks import common


def test_canonical_hash_preserves_existing_unicode_manifest_format():
    expected = hashlib.sha256('{"max_tokens":128,"prompt":"你好"}'.encode("utf-8")).hexdigest()
    assert common.sha256_json({"prompt": "你好", "max_tokens": 128}) == expected
    assert common.sha256_json({"max_tokens": 128, "prompt": "你好"}) == expected


def test_fingerprints_include_shared_helpers_and_each_executed_entrypoint(monkeypatch):
    from benchmarks import benchmark_ragged_prefill, diagnose_ragged_prefill

    monkeypatch.setattr(common, "run_metadata_command", lambda command: {
        "available": True, "stdout": "commit" if "rev-parse" in command else "", "error": None})
    chat_path = Path(__file__).resolve().parents[1] / "benchmarks/benchmark_chat_graph.py"
    chat = common.source_metadata(extra_files=(chat_path,))
    ragged = benchmark_ragged_prefill.source_fingerprint()
    diagnostic = diagnose_ragged_prefill.source_fingerprint()
    for report, expected in (
        (chat, {"benchmarks/benchmark_chat_graph.py"}),
        (ragged, {"benchmarks/benchmark_ragged_prefill.py"}),
        (diagnostic, {"benchmarks/diagnose_ragged_prefill.py", "benchmarks/benchmark_ragged_prefill.py"}),
    ):
        files = report["source_files_sha256"]
        assert {"benchmarks/common.py", "mini_engine/ops.py", *expected} <= files.keys()
        assert report["source_tree_sha256"] == common.sha256_json(files)
        assert not report["git_dirty"]
