"""PowerShell: python -m mini_engine --model D:\\models\\Qwen3-0.6B --prompt hello"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .cli import add_runner_arguments, runner_config_from_args
from .model import NativeQwen3Runner, NativeQwen36Runner


def main():
    parser = argparse.ArgumentParser(description="Single-request native Qwen3 and Qwen3.6 inference")
    add_runner_arguments(parser)
    parser.add_argument("--prompt")
    parser.add_argument("--raw-prompt", action="store_true", help="encode the prompt without a chat template")
    parser.add_argument("--chat", action="store_true", help="start an interactive multi-turn chat")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--speculative", choices=["none", "prompt_lookup", "mtp"], default="none")
    parser.add_argument("--max-draft-tokens", type=int, help="draft cap (default: 1 for MTP, 4 for prompt lookup)")
    parser.add_argument("--adaptive-draft", action="store_true")
    parser.add_argument("--expert-slots", type=int, help="GPU expert slots for a local Qwen3.6 GPTQ model")
    parser.add_argument("--resident-expert-layers", nargs="+", type=int, default=(), metavar="LAYER",
                        help="keep all routed experts of these zero-based Qwen3.6 layers on CUDA")
    parser.add_argument("--overlap-expert-decode", action="store_true",
                        help="try GPU slot lookup and overlapping expert offload for small Qwen3.6 decode batches")
    parser.add_argument("--profile-experts", action="store_true", help="measure Qwen3.6 expert phase times")
    args = parser.parse_args()
    if args.max_draft_tokens is None:
        args.max_draft_tokens = 1 if args.speculative == "mtp" else 4
    if args.cuda_graph and args.speculative == "prompt_lookup":
        parser.error("--cuda-graph supports MTP speculation on Qwen3.6")
    if not args.chat and args.prompt is None:
        parser.error("--prompt is required unless --chat is used")
    if args.max_new_tokens <= 0 or args.max_draft_tokens <= 0:
        parser.error("token limits must be positive")
    if args.raw_prompt and (args.chat or args.speculative == "prompt_lookup"):
        parser.error("--raw-prompt requires one-shot generation with plain decode or MTP")
    model_config = Path(args.model) / "config.json"
    is_qwen36 = False
    if model_config.is_file():
        descriptor = json.loads(model_config.read_text(encoding="utf-8"))
        is_qwen36 = descriptor.get("model_type") in {"qwen3_5_moe", "qwen3_5_moe_text"}
    try:
        if is_qwen36:
            if (args.speculative == "prompt_lookup" or args.fuse_projections
                    or args.quantization not in {"none", "int4"}):
                raise ValueError("local Qwen3.6 GPTQ requires checkpoint INT4 and supports MTP speculation")
            if args.dtype != "bf16":
                raise ValueError("local Qwen3.6 GPTQ requires --dtype bf16")
            if args.speculative == "mtp" and args.max_draft_tokens != 1:
                raise ValueError("Qwen3.6 MTP requires --max-draft-tokens 1")
            args.quantization, args.quant_backend = "none", "reference"
        elif args.speculative == "mtp":
            raise ValueError("MTP requires a local Qwen3.6 GPTQ checkpoint")
        elif (args.expert_slots is not None or args.profile_experts or args.resident_expert_layers
              or args.overlap_expert_decode):
            raise ValueError("expert options require a local Qwen3.6 GPTQ checkpoint")
        config = runner_config_from_args(args)
    except ValueError as error:
        parser.error(str(error))
    if is_qwen36:
        if args.expert_slots is not None and args.expert_slots <= 0:
            parser.error("--expert-slots must be positive")
        if args.overlap_expert_decode and config.device.split(":", 1)[0] != "cuda":
            parser.error("--overlap-expert-decode requires CUDA")
        if args.resident_expert_layers:
            if config.device.split(":", 1)[0] != "cuda":
                parser.error("--resident-expert-layers requires CUDA")
            layers = descriptor.get("text_config", descriptor)["layer_types"]
            if (len(args.resident_expert_layers) != len(set(args.resident_expert_layers))
                    or any(not 0 <= index < len(layers) for index in args.resident_expert_layers)):
                parser.error(f"--resident-expert-layers requires distinct indices in 0..{len(layers) - 1}")
        runner = NativeQwen36Runner.from_pretrained(
            args.model, device=config.device, num_blocks=config.num_blocks, block_size=config.block_size,
            enable_thinking=config.enable_thinking, sampling_backend=config.sampling_backend,
            expert_slots=args.expert_slots if args.expert_slots is not None else 512,
            group_size=args.quant_group_size, profile_experts=args.profile_experts,
            ops_backend=config.ops_backend, enable_mtp=args.speculative == "mtp", use_cuda_graph=config.use_cuda_graph,
            resident_expert_layers=args.resident_expert_layers,
            overlap_expert_decode=args.overlap_expert_decode,
        )
    else:
        runner = NativeQwen3Runner.from_pretrained(config.model_name_or_path, **config.runner_kwargs())
    try:
        if args.chat:
            messages = []
            print("mini-engine chat; type /exit to quit, /clear to reset.")
            while True:
                try:
                    user_text = input("you> ")
                except (EOFError, KeyboardInterrupt):
                    print()
                    break
                if user_text.strip() == "/exit":
                    break
                if user_text.strip() == "/clear":
                    messages = []
                    print("conversation cleared")
                    continue
                if not user_text.strip():
                    continue
                messages.append({"role": "user", "content": user_text})
                if args.speculative != "none":
                    result = runner.generate_speculative(messages=messages, max_new_tokens=args.max_new_tokens,
                        max_draft_tokens=args.max_draft_tokens, adaptive_draft=args.adaptive_draft).text
                else:
                    result = runner.chat(messages, args.max_new_tokens, use_cuda_graph=args.cuda_graph)
                messages.append({"role": "assistant", "content": result})
                print(f"assistant> {result}")
        else:
            if args.speculative != "none":
                result = runner.generate_speculative(args.prompt, args.max_new_tokens,
                    max_draft_tokens=args.max_draft_tokens, adaptive_draft=args.adaptive_draft,
                    raw_prompt=args.raw_prompt)
            else:
                generation_options = {"use_cuda_graph": args.cuda_graph}
                if args.raw_prompt:
                    generation_options["raw_prompt"] = True
                result = runner.generate_incremental(args.prompt, args.max_new_tokens, **generation_options)
            payload = asdict(result)
            if is_qwen36:
                payload["quantization"] = "GPTQ INT4 routed experts, BF16 activations"
                payload["experts"] = runner.model.expert_manager.stats()
                payload["backends"] = runner.ops.report()
                if args.cuda_graph:
                    payload["cuda_graph"] = runner.chat_graph_status()
            else:
                payload["quantization"] = runner.model.quantization_report
                payload["backends"] = runner.model.backend_report()
            print(json.dumps(payload, ensure_ascii=False, indent=2))
    finally:
        runner.close()


if __name__ == "__main__":
    main()
