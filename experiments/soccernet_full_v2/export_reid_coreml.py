"""Export the soccer CLIP ReID checkpoint as a fixed-batch Core ML package."""

import argparse
import json
from pathlib import Path
import platform
import shutil
import time

import torch

from experiments.ap3d_no_quality_v2.evaluate import load_model
from soccer_gif_reid.common import digest_file

SUPPORTED_ARCHITECTURES = {"GIF-CLIP-ViT-L14-Proj", "GIF-CLIP-ViT-B16-Proj"}


def coreml_checkpoint_kind(payload):
    """Return the supported self-contained CLIP checkpoint identifier, if any."""
    if payload.get("kind") == "clip":
        return "clip"
    architecture = payload.get("architecture")
    return architecture if architecture in SUPPORTED_ARCHITECTURES else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--compile", action="store_true",
                        help="Also save a precompiled .mlmodelc sibling for lower startup cost")
    args = parser.parse_args()
    if platform.system() != "Darwin":
        parser.error("Core ML export requires macOS")
    if not args.checkpoint.is_file():
        parser.error(f"Missing checkpoint: {args.checkpoint}")
    sidecars = (args.output.with_suffix(".json"), args.output.with_suffix(".adapter.pt"),
                args.output.with_suffix(".mlmodelc"))
    if args.output.exists() or any(path.exists() for path in sidecars):
        parser.error("Core ML output or metadata already exists")
    if args.output.suffix != ".mlpackage":
        parser.error("Core ML output must end in .mlpackage")
    if args.batch_size < 1:
        parser.error("Batch size must be positive")
    try:
        import coremltools as ct
    except ImportError as exc:
        parser.error("Install the coreml optional dependency before exporting")

    model, payload = load_model(args.checkpoint, "cpu")
    checkpoint_kind = coreml_checkpoint_kind(payload)
    if checkpoint_kind is None:
        parser.error("Core ML export currently supports only CLIP checkpoints")
    example = torch.zeros(args.batch_size, 3, 224, 224)
    started = time.perf_counter()
    exported = torch.export.export(model, (example,)).run_decompositions({})
    converted = ct.convert(
        exported, minimum_deployment_target=ct.target.macOS13,
        compute_precision=ct.precision.FLOAT16, convert_to="mlprogram")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    converted.save(str(args.output))
    spec = converted.get_spec()
    adapter_path = args.output.with_suffix(".adapter.pt")
    prefix = "number_adapter."
    adapter_state = {
        key[len(prefix):]: value.cpu() for key, value in payload["model"].items()
        if key.startswith(prefix)
    }
    torch.save(adapter_state, adapter_path)
    compiled_path = None
    if args.compile:
        temporary = Path(ct.models.utils.compile_model(str(args.output)))
        compiled_path = args.output.with_suffix(".mlmodelc")
        shutil.copytree(temporary, compiled_path)
    metadata = {
        "format": "soccer-reid-coreml-v1",
        "checkpoint_sha256": digest_file(args.checkpoint),
        "batch_size": args.batch_size,
        "input_shape": [args.batch_size, 3, 224, 224],
        "input_name": spec.description.input[0].name,
        "output_name": spec.description.output[0].name,
        "checkpoint_kind": checkpoint_kind,
        "checkpoint_config": payload.get("config", {}),
        "number_adapter_sha256": digest_file(adapter_path),
        "compiled_model": compiled_path.name if compiled_path is not None else None,
        "precision": "FLOAT16",
        "minimum_deployment_target": "macOS13",
        "coremltools_version": ct.__version__,
        "torch_version": torch.__version__,
        "conversion_seconds": time.perf_counter() - started,
    }
    args.output.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata), flush=True)


if __name__ == "__main__":
    main()
