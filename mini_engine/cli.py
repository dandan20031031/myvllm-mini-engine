"""Native startup arguments shared by the command-line entry point."""

from .config import QuantConfig, RunnerConfig


def add_runner_arguments(parser):
    """Register the model and execution options for single-request generation."""
    group = parser.add_argument_group("model and execution")
    group.add_argument("--model", default="Qwen/Qwen3-0.6B")
    group.add_argument("--device", default="cuda")
    group.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    group.add_argument("--num-blocks", type=int, default=256)
    group.add_argument("--block-size", type=int, default=16)
    for name, choices in RunnerConfig.BACKENDS.items():
        default = "reference" if name == "quant" else "torch"
        group.add_argument(f"--{name}-backend", choices=choices, default=default,
                           help=f"{name} implementation; compute kernels come from dandan_ops")
    group.add_argument("--quantization", choices=(
        "none", "int8", "int4", "fp8", "fp8_e4m3", "fp8_e5m2", "mxfp8", "nvfp4"), default="none",
        help="not available; weight quantization belongs to dandan_ops")
    group.add_argument("--quant-group-size", type=int, default=128)
    group.add_argument("--fuse-projections", action="store_true",
                       help="fuse QKV and Gate/Up projections into concatenated matmuls")
    group.add_argument("--cuda-graph", action="store_true",
                       help="capture decode and greedy sampling; requires dandan_ops CUDA")
    group.add_argument("--local-files-only", action="store_true")
    group.add_argument("--thinking", action="store_true")
    group.add_argument("--ops-backend", choices=("auto", "dandan"), default="auto",
                       help="operator implementation (dandan_ops is the only compute backend)")


def runner_config_from_args(args) -> RunnerConfig:
    quantization = None if args.quantization == "none" else QuantConfig(
        args.quantization, activation_dtype=args.dtype, group_size=args.quant_group_size)
    return RunnerConfig(
        model_name_or_path=args.model, device=args.device, dtype=args.dtype,
        num_blocks=args.num_blocks, block_size=args.block_size,
        **{name + "_backend": getattr(args, name + "_backend") for name in RunnerConfig.BACKENDS},
        quantization=quantization, fuse_projections=args.fuse_projections,
        local_files_only=args.local_files_only, enable_thinking=args.thinking,
        use_cuda_graph=args.cuda_graph, ops_backend=args.ops_backend,
    )
