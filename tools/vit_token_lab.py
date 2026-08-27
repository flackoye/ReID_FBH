"""A minimal, inspectable Vision Transformer token-flow experiment.

The lab covers patch embedding, CLS/position embeddings, one self-attention
sublayer, and a residual connection. It is intentionally not a full ViT model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn


class VitTokenLab(nn.Module):
    """Expose the important intermediate tensors in a tiny ViT-style flow."""

    def __init__(
        self,
        image_height: int = 256,
        image_width: int = 128,
        patch_size: int = 16,
        embedding_dim: int = 384,
        num_heads: int = 6,
    ) -> None:
        super().__init__()
        if image_height % patch_size or image_width % patch_size:
            raise ValueError("Image dimensions must be divisible by patch_size")
        if embedding_dim % num_heads:
            raise ValueError("embedding_dim must be divisible by num_heads")

        self.grid_height = image_height // patch_size
        self.grid_width = image_width // patch_size
        self.patch_count = self.grid_height * self.grid_width

        # A non-overlapping Conv2d performs the same learned projection on each
        # patch and returns [batch, embedding_dim, grid_h, grid_w].
        self.patch_embedding = nn.Conv2d(
            in_channels=3,
            out_channels=embedding_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embedding_dim))
        self.position_embedding = nn.Parameter(
            torch.zeros(1, self.patch_count + 1, embedding_dim)
        )
        self.norm = nn.LayerNorm(embedding_dim)
        self.attention = nn.MultiheadAttention(
            embed_dim=embedding_dim,
            num_heads=num_heads,
            dropout=0.0,
            batch_first=True,
        )

        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.position_embedding, std=0.02)

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        patch_grid = self.patch_embedding(images)
        patch_tokens = patch_grid.flatten(2).transpose(1, 2)

        cls_tokens = self.cls_token.expand(images.shape[0], -1, -1)
        tokens_with_cls = torch.cat((cls_tokens, patch_tokens), dim=1)
        positioned_tokens = tokens_with_cls + self.position_embedding

        normalized_tokens = self.norm(positioned_tokens)
        attention_output, attention_weights = self.attention(
            normalized_tokens,
            normalized_tokens,
            normalized_tokens,
            need_weights=True,
            average_attn_weights=False,
        )
        encoded_tokens = positioned_tokens + attention_output
        cls_feature = encoded_tokens[:, 0]

        return {
            "patch_grid": patch_grid,
            "patch_tokens": patch_tokens,
            "tokens_with_cls": tokens_with_cls,
            "positioned_tokens": positioned_tokens,
            "attention_output": attention_output,
            "attention_weights": attention_weights,
            "encoded_tokens": encoded_tokens,
            "cls_feature": cls_feature,
        }


def shape_of(tensor: torch.Tensor) -> list[int]:
    return list(tensor.shape)


def run_lab(output_path: Path, patch_size: int = 16) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Activate the reid_fbh Conda environment first."
        )

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    device = torch.device("cuda:0")

    batch_size = 2
    image_height = 256
    image_width = 128
    embedding_dim = 384
    num_heads = 6

    model = VitTokenLab(
        image_height=image_height,
        image_width=image_width,
        patch_size=patch_size,
        embedding_dim=embedding_dim,
        num_heads=num_heads,
    ).to(device)
    images = torch.randn(
        batch_size, 3, image_height, image_width, device=device
    )

    torch.cuda.reset_peak_memory_stats(device)
    outputs = model(images)

    # A tiny artificial loss only proves that gradients can flow from the CLS
    # feature back to patch/CLS/position parameters. It is not a ReID loss.
    loss = outputs["cls_feature"].square().mean()
    loss.backward()
    torch.cuda.synchronize(device)

    attention_row_sums = outputs["attention_weights"].sum(dim=-1)
    row_sum_error = (attention_row_sums - 1.0).abs().max().item()
    expected_patch_count = (image_height // patch_size) * (
        image_width // patch_size
    )

    report = {
        "experiment": "vit-token-flow-lab-v1",
        "scope": "patch embedding through one self-attention sublayer",
        "environment": {
            "torch_version": torch.__version__,
            "torch_cuda_runtime": torch.version.cuda,
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device),
        },
        "configuration": {
            "batch_size": batch_size,
            "image_height": image_height,
            "image_width": image_width,
            "patch_size": patch_size,
            "embedding_dim": embedding_dim,
            "num_heads": num_heads,
            "dimension_per_head": embedding_dim // num_heads,
        },
        "shapes": {
            "images": shape_of(images),
            "patch_grid": shape_of(outputs["patch_grid"]),
            "patch_tokens": shape_of(outputs["patch_tokens"]),
            "tokens_with_cls": shape_of(outputs["tokens_with_cls"]),
            "positioned_tokens": shape_of(outputs["positioned_tokens"]),
            "attention_output": shape_of(outputs["attention_output"]),
            "attention_weights": shape_of(outputs["attention_weights"]),
            "encoded_tokens": shape_of(outputs["encoded_tokens"]),
            "cls_feature": shape_of(outputs["cls_feature"]),
        },
        "checks": {
            "expected_patch_count": expected_patch_count,
            "actual_patch_count": outputs["patch_tokens"].shape[1],
            "token_count_after_cls": outputs["tokens_with_cls"].shape[1],
            "attention_rows_sum_to_one_max_error": row_sum_error,
            "patch_embedding_gradient_nonzero": bool(
                model.patch_embedding.weight.grad.abs().sum().item() > 0
            ),
            "cls_token_gradient_nonzero": bool(
                model.cls_token.grad.abs().sum().item() > 0
            ),
            "position_embedding_gradient_nonzero": bool(
                model.position_embedding.grad.abs().sum().item() > 0
            ),
        },
        "artificial_loss": loss.item(),
        "peak_cuda_memory_mib": round(
            torch.cuda.max_memory_allocated(device) / 1024**2, 2
        ),
    }

    if report["checks"]["actual_patch_count"] != expected_patch_count:
        raise AssertionError("Patch count does not match the image/patch geometry")
    if report["checks"]["token_count_after_cls"] != expected_patch_count + 1:
        raise AssertionError("CLS token was not added exactly once")
    if row_sum_error > 1e-5:
        raise AssertionError("Attention weights do not sum to one")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Run the minimal ViT token lab")
    parser.add_argument(
        "--output",
        type=Path,
        default=project_root / "reports" / "t005_vit_token_lab.json",
    )
    parser.add_argument(
        "--patch-size",
        type=int,
        default=16,
        help="Square patch size used by the patch projection (default: 16)",
    )
    args = parser.parse_args()

    report = run_lab(args.output.resolve(), patch_size=args.patch_size)
    print(f"device: {report['environment']['device']}")
    for name, shape in report["shapes"].items():
        print(f"{name}: {shape}")
    print(f"attention row-sum max error: "
          f"{report['checks']['attention_rows_sum_to_one_max_error']:.2e}")
    print(f"peak CUDA memory: {report['peak_cuda_memory_mib']} MiB")
    print(f"report: {args.output.resolve()}")


if __name__ == "__main__":
    main()
