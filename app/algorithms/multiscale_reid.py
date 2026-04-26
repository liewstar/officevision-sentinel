from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, random_split
from PIL import Image
from torchvision import datasets, models, transforms


def build_image_folder_datasets(
    data_root: str | Path,
    image_size: int = 112,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[Dataset, Dataset, list[str]]:
    root = Path(data_root)
    base_dataset = datasets.ImageFolder(root=str(root), transform=None)
    if len(base_dataset.classes) < 2:
        raise ValueError("训练数据至少需要 2 个身份类别")
    if len(base_dataset.samples) < 4:
        raise ValueError("训练数据量过少，至少需要 4 张图片")

    val_size = max(1, int(len(base_dataset) * val_ratio))
    train_size = max(1, len(base_dataset) - val_size)
    if train_size + val_size > len(base_dataset):
        val_size = len(base_dataset) - train_size
    if val_size <= 0:
        val_size = 1
        train_size = len(base_dataset) - 1
    if train_size <= 0:
        raise ValueError("训练集为空，请增加样本数量")

    generator = torch.Generator().manual_seed(seed)
    train_subset, val_subset = random_split(base_dataset, [train_size, val_size], generator=generator)

    train_transform = build_reid_transform(image_size=image_size, train=True)
    val_transform = build_reid_transform(image_size=image_size, train=False)
    train_dataset = TransformSubset(train_subset, train_transform)
    val_dataset = TransformSubset(val_subset, val_transform)
    return train_dataset, val_dataset, list(base_dataset.classes)


def build_reid_transform(image_size: int = 112, train: bool = False):
    ops: list = [EnsurePILImage()]
    if train:
        ops.extend(
            [
                transforms.Resize((image_size + 8, image_size + 8)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomCrop((image_size, image_size)),
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.02),
            ]
        )
    else:
        ops.append(transforms.Resize((image_size, image_size)))

    ops.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return transforms.Compose(ops)


class EnsurePILImage:
    def __call__(self, image):
        if isinstance(image, Image.Image):
            return image
        return transforms.ToPILImage()(image)


class TransformSubset(Dataset):
    def __init__(self, subset, transform) -> None:
        self.subset = subset
        self.transform = transform

    def __len__(self) -> int:
        return len(self.subset)

    def __getitem__(self, index: int):
        image, label = self.subset[index]
        if self.transform is not None:
            image = self.transform(image)
        return image, label


class LightMultiScaleFusionNet(nn.Module):
    def __init__(
        self,
        num_classes: int = 0,
        embedding_dim: int = 256,
        input_size: int = 112,
        use_imagenet_pretrained: bool = False,
    ) -> None:
        super().__init__()
        weights = None
        if use_imagenet_pretrained:
            weights = models.MobileNet_V3_Small_Weights.DEFAULT

        backbone = models.mobilenet_v3_small(weights=weights)
        features = backbone.features
        self.stage2 = nn.Sequential(*features[:3])
        self.stage3 = nn.Sequential(*features[3:9])
        self.stage4 = nn.Sequential(*features[9:])

        stage_channels = self._infer_stage_channels(input_size)
        branch_dim = max(64, embedding_dim // 2)
        self.projections = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(channels, branch_dim, kernel_size=1, bias=False),
                    nn.BatchNorm2d(branch_dim),
                    nn.ReLU(inplace=True),
                )
                for channels in stage_channels
            ]
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.gate = nn.Sequential(
            nn.Linear(branch_dim * 3, branch_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.1),
            nn.Linear(branch_dim, 3),
        )
        self.embedding_fc = nn.Linear(branch_dim * 3, embedding_dim, bias=False)
        self.embedding_bn = nn.BatchNorm1d(embedding_dim)
        self.embedding_bn.bias.requires_grad_(False)
        self.classifier = nn.Linear(embedding_dim, num_classes) if num_classes > 0 else None

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.forward_features(x)
        embedding = self.forward_embedding(features)
        logits = self.classifier(embedding) if self.classifier is not None else None
        return {
            "embedding": embedding,
            "logits": logits,
            "attention": features["attention"],
        }

    def forward_features(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        feat2 = self.stage2(x)
        feat3 = self.stage3(feat2)
        feat4 = self.stage4(feat3)

        pooled_vectors: list[torch.Tensor] = []
        for feature_map, projection in zip((feat2, feat3, feat4), self.projections):
            projected = projection(feature_map)
            pooled = self.pool(projected).flatten(1)
            pooled_vectors.append(pooled)

        gate_input = torch.cat(pooled_vectors, dim=1)
        attention = torch.softmax(self.gate(gate_input), dim=1)
        fused = torch.cat(
            [
                pooled_vectors[index] * attention[:, index : index + 1]
                for index in range(len(pooled_vectors))
            ],
            dim=1,
        )
        return {
            "fused": fused,
            "attention": attention,
        }

    def forward_embedding(self, features: dict[str, torch.Tensor]) -> torch.Tensor:
        embedding = self.embedding_fc(features["fused"])
        embedding = self.embedding_bn(embedding)
        embedding = F.normalize(embedding, dim=1)
        return embedding

    def _infer_stage_channels(self, input_size: int) -> tuple[int, int, int]:
        with torch.no_grad():
            dummy = torch.zeros(1, 3, input_size, input_size)
            feat2 = self.stage2(dummy)
            feat3 = self.stage3(feat2)
            feat4 = self.stage4(feat3)
        return feat2.shape[1], feat3.shape[1], feat4.shape[1]


def build_multiscale_reid_model(
    num_classes: int = 0,
    embedding_dim: int = 256,
    input_size: int = 112,
    use_imagenet_pretrained: bool = False,
) -> LightMultiScaleFusionNet:
    return LightMultiScaleFusionNet(
        num_classes=num_classes,
        embedding_dim=embedding_dim,
        input_size=input_size,
        use_imagenet_pretrained=use_imagenet_pretrained,
    )


def build_inference_transform(image_size: int = 112):
    return build_reid_transform(image_size=image_size, train=False)


def load_multiscale_reid_checkpoint(
    weights_path: str | Path,
    device: str | torch.device = "cpu",
) -> dict:
    checkpoint = torch.load(str(weights_path), map_location=device)
    if isinstance(checkpoint, dict):
        return checkpoint
    return {"model_state": checkpoint}


def build_reid_dataloader(
    dataset: Dataset,
    batch_size: int = 16,
    shuffle: bool = False,
    num_workers: int = 0,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def batch_hard_triplet_loss(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    margin: float = 0.30,
) -> torch.Tensor:
    if embeddings.ndim != 2:
        raise ValueError("embeddings 必须为二维张量")

    distances = torch.cdist(embeddings, embeddings, p=2)
    label_matrix = labels.unsqueeze(0) == labels.unsqueeze(1)
    eye_mask = torch.eye(len(labels), device=labels.device, dtype=torch.bool)
    positive_mask = label_matrix & ~eye_mask
    negative_mask = ~label_matrix

    hardest_positive_list: list[torch.Tensor] = []
    hardest_negative_list: list[torch.Tensor] = []

    for row_index in range(len(labels)):
        positive_distances = distances[row_index][positive_mask[row_index]]
        negative_distances = distances[row_index][negative_mask[row_index]]
        if positive_distances.numel() == 0 or negative_distances.numel() == 0:
            continue
        hardest_positive_list.append(positive_distances.max())
        hardest_negative_list.append(negative_distances.min())

    if not hardest_positive_list:
        return embeddings.new_tensor(0.0)

    hardest_positive = torch.stack(hardest_positive_list)
    hardest_negative = torch.stack(hardest_negative_list)
    return F.relu(hardest_positive - hardest_negative + margin).mean()


def compute_top1_accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    if logits is None or logits.numel() == 0:
        return 0.0
    predictions = logits.argmax(dim=1)
    return float((predictions == labels).float().mean().item())


def cosine_margin_score(embedding_a: torch.Tensor, embedding_b: torch.Tensor) -> torch.Tensor:
    embedding_a = F.normalize(embedding_a, dim=-1)
    embedding_b = F.normalize(embedding_b, dim=-1)
    return (embedding_a * embedding_b).sum(dim=-1)


def count_trainable_parameters(model: nn.Module) -> int:
    return int(sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad))


def suggest_device(device: str | None = None):
    if device:
        normalized = str(device).strip().lower()
        if normalized in {"directml", "dml"}:
            import torch_directml

            return torch_directml.device()
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    try:
        import torch_directml

        return torch_directml.device()
    except Exception:
        pass
    return torch.device("cpu")


def estimate_model_size_mb(model: nn.Module) -> float:
    total_params = sum(parameter.numel() for parameter in model.parameters())
    return round(total_params * 4 / (1024 * 1024), 2)


def cosine_scheduler_ratio(epoch: int, total_epochs: int) -> float:
    if total_epochs <= 1:
        return 1.0
    progress = epoch / max(1, total_epochs - 1)
    return 0.5 * (1.0 + math.cos(math.pi * progress))
