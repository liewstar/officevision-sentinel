from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.algorithms.multiscale_reid import (
    batch_hard_triplet_loss,
    build_image_folder_datasets,
    build_multiscale_reid_model,
    build_reid_dataloader,
    compute_top1_accuracy,
    cosine_scheduler_ratio,
    count_trainable_parameters,
    estimate_model_size_mb,
    suggest_device,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练轻量多尺度融合人脸 ReID 模型")
    parser.add_argument("--data-root", required=True, help="数据集根目录，按 ImageFolder 组织")
    parser.add_argument("--output", default="weights/reid/multiscale_face_reid.pt", help="模型输出路径")
    parser.add_argument("--epochs", type=int, default=20, help="训练轮数")
    parser.add_argument("--batch-size", type=int, default=16, help="批大小")
    parser.add_argument("--num-workers", type=int, default=0, help="数据加载线程数")
    parser.add_argument("--lr", type=float, default=1e-3, help="初始学习率")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="权重衰减")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="验证集比例")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--image-size", type=int, default=112, help="输入尺寸")
    parser.add_argument("--embedding-dim", type=int, default=256, help="嵌入维度")
    parser.add_argument("--triplet-margin", type=float, default=0.3, help="Triplet 损失 margin")
    parser.add_argument("--cls-weight", type=float, default=1.0, help="分类损失权重")
    parser.add_argument("--metric-weight", type=float, default=0.6, help="度量损失权重")
    parser.add_argument("--device", default="auto", help="设备，例如 cpu / cuda")
    parser.add_argument("--use-imagenet-pretrained", action="store_true", help="是否使用 ImageNet 预训练")
    return parser.parse_args()


def train_one_epoch(model, loader, optimizer, device, args) -> dict[str, float]:
    model.train()
    total_loss = 0.0
    total_cls_loss = 0.0
    total_metric_loss = 0.0
    total_acc = 0.0
    steps = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        embeddings = outputs["embedding"]
        logits = outputs["logits"]

        cls_loss = F.cross_entropy(logits, labels)
        metric_loss = batch_hard_triplet_loss(embeddings, labels, margin=args.triplet_margin)
        loss = args.cls_weight * cls_loss + args.metric_weight * metric_loss

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        total_loss += float(loss.item())
        total_cls_loss += float(cls_loss.item())
        total_metric_loss += float(metric_loss.item())
        total_acc += compute_top1_accuracy(logits, labels)
        steps += 1

    return {
        "loss": total_loss / max(1, steps),
        "cls_loss": total_cls_loss / max(1, steps),
        "metric_loss": total_metric_loss / max(1, steps),
        "top1": total_acc / max(1, steps),
    }


@torch.no_grad()
def evaluate(model, loader, device, args) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_cls_loss = 0.0
    total_metric_loss = 0.0
    total_acc = 0.0
    steps = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        embeddings = outputs["embedding"]
        logits = outputs["logits"]

        cls_loss = F.cross_entropy(logits, labels)
        metric_loss = batch_hard_triplet_loss(embeddings, labels, margin=args.triplet_margin)
        loss = args.cls_weight * cls_loss + args.metric_weight * metric_loss

        total_loss += float(loss.item())
        total_cls_loss += float(cls_loss.item())
        total_metric_loss += float(metric_loss.item())
        total_acc += compute_top1_accuracy(logits, labels)
        steps += 1

    return {
        "loss": total_loss / max(1, steps),
        "cls_loss": total_cls_loss / max(1, steps),
        "metric_loss": total_metric_loss / max(1, steps),
        "top1": total_acc / max(1, steps),
    }


def save_checkpoint(output_path: Path, model, args, class_names, best_metrics) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_state": model.state_dict(),
        "class_names": class_names,
        "config": {
            "embedding_dim": args.embedding_dim,
            "image_size": args.image_size,
            "use_imagenet_pretrained": args.use_imagenet_pretrained,
        },
        "metrics": best_metrics,
    }
    torch.save(checkpoint, output_path)


def main() -> int:
    args = parse_args()
    torch.manual_seed(args.seed)

    device = suggest_device(None if args.device in {"", "auto"} else args.device)
    train_dataset, val_dataset, class_names = build_image_folder_datasets(
        data_root=args.data_root,
        image_size=args.image_size,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    train_loader = build_reid_dataloader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    val_loader = build_reid_dataloader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    model = build_multiscale_reid_model(
        num_classes=len(class_names),
        embedding_dim=args.embedding_dim,
        input_size=args.image_size,
        use_imagenet_pretrained=args.use_imagenet_pretrained,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    print(f"device={device}")
    print(f"train_samples={len(train_dataset)} val_samples={len(val_dataset)} classes={len(class_names)}")
    print(f"params={count_trainable_parameters(model)} size_mb={estimate_model_size_mb(model)}")

    best_top1 = -1.0
    best_metrics: dict[str, float] = {}
    output_path = Path(args.output)

    for epoch in range(1, args.epochs + 1):
        lr_ratio = cosine_scheduler_ratio(epoch - 1, args.epochs)
        for param_group in optimizer.param_groups:
            param_group["lr"] = args.lr * max(0.05, lr_ratio)

        train_metrics = train_one_epoch(model, train_loader, optimizer, device, args)
        val_metrics = evaluate(model, val_loader, device, args)

        print(
            f"epoch={epoch:03d} "
            f"train_loss={train_metrics['loss']:.4f} train_top1={train_metrics['top1']:.4f} "
            f"val_loss={val_metrics['loss']:.4f} val_top1={val_metrics['top1']:.4f}"
        )

        if val_metrics["top1"] >= best_top1:
            best_top1 = val_metrics["top1"]
            best_metrics = dict(val_metrics)
            save_checkpoint(output_path, model, args, class_names, best_metrics)

    print("best_metrics=", json.dumps(best_metrics, ensure_ascii=False))
    print(f"saved={output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
