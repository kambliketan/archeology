"""Export a trained ResNet checkpoint to ONNX, SavedModel, and TFLite formats."""
from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path
from typing import Optional, Sequence

import onnx
import tensorflow as tf
import torch
from onnx_tf.backend import prepare

from .model import build_resnet_classifier


def _load_model(checkpoint_path: Path, device: torch.device, num_classes: Optional[int] = None) -> tuple[torch.nn.Module, Sequence[str]]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    label_names = checkpoint.get("label_names")
    if label_names is None and num_classes is None:
        raise ValueError("Checkpoint must contain 'label_names' or --num-classes must be provided.")
    if label_names is not None:
        num_classes = len(label_names)
    if num_classes is None:
        raise ValueError("Unable to determine num_classes for the model.")

    model = build_resnet_classifier(num_classes=num_classes)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    model.to(device)
    return model, label_names


def _export_to_onnx(model: torch.nn.Module, image_size: int, onnx_path: Path) -> None:
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 3, image_size, image_size, device=next(model.parameters()).device)
    torch.onnx.export(
        model,
        dummy,
        onnx_path,
        input_names=["input"],
        output_names=["logits"],
        opset_version=14,
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
    )


def _onnx_to_saved_model(onnx_path: Path, saved_model_dir: Path) -> None:
    if saved_model_dir.exists():
        shutil.rmtree(saved_model_dir)
    onnx_model = onnx.load(str(onnx_path))
    tf_rep = prepare(onnx_model)
    tf_rep.export_graph(str(saved_model_dir))


def _saved_model_to_tflite(saved_model_dir: Path, tflite_path: Path, optimize: bool) -> None:
    converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model_dir))
    if optimize:
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()
    tflite_path.parent.mkdir(parents=True, exist_ok=True)
    tflite_path.write_bytes(tflite_model)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert a PyTorch checkpoint into TFLite format.")
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/checkpoints/best.pt"))
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--onnx-path", type=Path, default=Path("artifacts/export/model.onnx"))
    parser.add_argument("--saved-model-dir", type=Path, default=Path("artifacts/export/saved_model"))
    parser.add_argument("--tflite-path", type=Path, default=Path("artifacts/export/model.tflite"))
    parser.add_argument("--num-classes", type=int, default=None, help="Override the number of classes if checkpoint lacks label names.")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--optimize", action="store_true", help="Enable TFLite default optimizations (e.g., dynamic range quantization).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)

    model, label_names = _load_model(args.checkpoint, device=device, num_classes=args.num_classes)
    print(f"Loaded checkpoint with {len(label_names) if label_names else args.num_classes} classes.")

    _export_to_onnx(model, args.image_size, args.onnx_path)
    print(f"ONNX model saved to {args.onnx_path}")

    _onnx_to_saved_model(args.onnx_path, args.saved_model_dir)
    print(f"TensorFlow SavedModel written to {args.saved_model_dir}")

    _saved_model_to_tflite(args.saved_model_dir, args.tflite_path, args.optimize)
    print(f"TFLite model exported to {args.tflite_path}")


if __name__ == "__main__":
    main()
