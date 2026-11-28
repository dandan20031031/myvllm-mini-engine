"""Startup parity, early rejection and cleanup without loading model weights."""

import argparse

import pytest
import torch

from mini_engine import RunnerConfig
from mini_engine.cli import add_runner_arguments, runner_config_from_args
from mini_engine.model import NativeQwen3Runner


def test_runner_arguments_translate_to_public_runner_api():
    options = [
        "--model", "local-model", "--dtype", "fp16", "--num-blocks", "64",
        "--sampling-backend", "cuda",
        "--quantization", "int4", "--quant-backend", "dandan", "--quant-group-size", "64",
        "--local-files-only", "--fuse-projections", "--cuda-graph",
    ]
    parser = argparse.ArgumentParser()
    add_runner_arguments(parser)
    config = runner_config_from_args(parser.parse_args(options))
    assert isinstance(config, RunnerConfig)
    kwargs = config.runner_kwargs()
    assert kwargs["dtype"] is torch.float16
    assert kwargs["quantization"].activation_dtype == "fp16"
    assert kwargs["quantization"].group_size == 64
    assert kwargs["use_cuda_graph"] and kwargs["local_files_only"]
    # Every translated option is accepted by the existing public API.
    import inspect
    inspect.signature(NativeQwen3Runner.from_pretrained).bind("local-model", **kwargs)


@pytest.mark.parametrize("invalid_options", [
    ["--device", "cpu", "--cuda-graph"],
    ["--device", "cpu", "--sampling-backend", "cuda"],
    ["--dtype", "fp32", "--cuda-graph"],
    ["--ops-backend", "ref"],
    ["--quant-backend", "dandan"],
    ["--num-blocks", "0"],
    ["--max-new-tokens", "0"],
])
def test_invalid_startup_fails_before_loading(monkeypatch, invalid_options):
    from mini_engine.__main__ import main as chat_main

    def unexpected(*args, **kwargs):
        pytest.fail("invalid startup reached model loading")

    monkeypatch.setattr(NativeQwen3Runner, "from_pretrained", unexpected)
    monkeypatch.setattr("sys.argv", ["mini_engine", "--model", "not-downloaded", "--prompt", "hello"] + invalid_options)
    with pytest.raises(SystemExit) as error:
        chat_main()
    assert error.value.code == 2


def test_generation_result_compatibility_imports():
    from mini_engine.model import IncrementalGenerationResult
    from mini_engine.model.outputs import IncrementalGenerationResult as SharedResult
    from mini_engine.model.qwen3 import IncrementalGenerationResult as ReferenceResult

    assert IncrementalGenerationResult is SharedResult is ReferenceResult
