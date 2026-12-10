from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor
from torchmetrics import Metric, MetricCollection
from torchmetrics.classification import (
    MulticlassAccuracy,
    MulticlassF1Score,
)

from hypertorch.data import (
    CoraDataset,
    DataLoader,
    LaplacianPositionalEncodingEnricher,
)
from hypertorch.node_classification import GCNClassifier
from hypertorch.train import MultiModelTrainer
from hypertorch.train.plot import LogParser, SplitsPlotter
from hypertorch.types import ModelConfig


class ScoreSplitGroupMetric(Metric):
    """Logs TRUE (correct) or FALSE (incorrect) prediction count within one confidence bucket."""

    full_state_update: bool | None = False
    count: Tensor

    def __init__(self, group_idx: int, num_groups: int, is_positive: bool) -> None:
        super().__init__()
        self.group_idx = group_idx
        self.num_groups = num_groups
        self.is_positive = is_positive
        self.add_state("count", default=torch.tensor(0.0), dist_reduce_fx="sum")

    def update(self, preds: Tensor, target: Tensor) -> None:
        probs = F.softmax(preds.detach().float(), dim=-1)
        confs, pred_classes = probs.max(dim=-1)
        is_correct = pred_classes == target.detach().long()

        low = self.group_idx / self.num_groups
        high = (self.group_idx + 1) / self.num_groups
        if self.group_idx == self.num_groups - 1:
            in_bucket = (confs >= low) & (confs <= high)
        else:
            in_bucket = (confs >= low) & (confs < high)

        tag_mask = is_correct if self.is_positive else ~is_correct
        self.count += (in_bucket & tag_mask).sum().float()

    def compute(self) -> Tensor:
        return self.count


class DatasetSplitClassMetric(Metric):
    """Logs sample count for one ground-truth class in the evaluated split."""

    full_state_update: bool | None = False
    count: Tensor

    def __init__(self, class_idx: int) -> None:
        super().__init__()
        self.class_idx = class_idx
        self.add_state("count", default=torch.tensor(0.0), dist_reduce_fx="sum")

    def update(self, preds: Tensor, target: Tensor) -> None:
        self.count += (target.detach().long() == self.class_idx).sum().float()

    def compute(self) -> Tensor:
        return self.count


def build_split_metrics(
    num_classes: int,
    num_groups: int = 8,
) -> MetricCollection:
    """Create a MetricCollection with score-group counts and per-class split counters."""
    metric_dict: dict[str, Metric | MetricCollection] = {
        "accuracy": MulticlassAccuracy(num_classes=num_classes, average="macro"),
        "f1": MulticlassF1Score(num_classes=num_classes, average="macro"),
    }

    for g_idx in range(num_groups):
        metric_dict[f"split_pos_{g_idx}"] = ScoreSplitGroupMetric(
            group_idx=g_idx,
            num_groups=num_groups,
            is_positive=True,
        )
        metric_dict[f"split_neg_{g_idx}"] = ScoreSplitGroupMetric(
            group_idx=g_idx,
            num_groups=num_groups,
            is_positive=False,
        )

    for c_idx in range(num_classes):
        metric_dict[f"split_class_{c_idx}"] = DatasetSplitClassMetric(class_idx=c_idx)

    return MetricCollection(metric_dict)


def main() -> None:
    num_workers = 4
    pe_features = 32

    print("Loading and preparing multiclass node-classification dataset (cora)...")
    dataset = CoraDataset(sampling_strategy="node", task="node-classification")
    num_classes = int(dataset.hdata.y.unique().numel())
    print(f"Detected {num_classes} unique class(es).")
    metrics = build_split_metrics(
        num_classes=num_classes,
        num_groups=8,
    )

    # Split nodes into train, val, and test (70/10/20)
    train_dataset, val_dataset, test_dataset = dataset.split(
        ratios=[0.7, 0.1, 0.2],
        node_space_setting="transductive",
        shuffle=True,
        seed=42,
    )

    print("Enriching node features...")
    train_dataset.enrich_node_features(
        enricher=LaplacianPositionalEncodingEnricher(
            num_features=pe_features,
            num_nodes=dataset.hdata.num_nodes,
        ),
        enrichment_mode="concatenate",
    )
    val_dataset.enrich_node_features_from(train_dataset)
    test_dataset.enrich_node_features_from(train_dataset)

    in_channels = int(train_dataset.hdata.x.shape[1])
    print(f"Total node feature dimension: {in_channels}")

    print("Creating dataloaders...")
    train_loader = DataLoader(
        train_dataset,
        sample_full_hypergraph=True,
        shuffle=False,
        num_workers=num_workers,
        persistent_workers=True,
    )
    val_loader = DataLoader(
        val_dataset,
        sample_full_hypergraph=True,
        shuffle=False,
        num_workers=num_workers,
        persistent_workers=True,
    )
    test_loader = DataLoader(
        test_dataset,
        sample_full_hypergraph=True,
        shuffle=False,
        num_workers=num_workers,
        persistent_workers=True,
    )

    model = GCNClassifier(
        classifier_config={
            "in_channels": in_channels,
            "hidden_channels": 64,
            "out_channels": num_classes,
            "num_layers": 2,
            "drop_rate": 0.5,
            "graph_reduction_strategy": "clique_expansion",
            "num_nodes": dataset.hdata.num_nodes,
        },
        lr=0.01,
        weight_decay=5e-4,
        metrics=metrics,
    )

    configs = [
        ModelConfig(
            name="gcn",
            version="node-classification",
            model=model,
            train_dataloader=train_loader,
            val_dataloader=val_loader,
            test_dataloader=test_loader,
        ),
    ]

    print("Starting training and evaluation...")
    with MultiModelTrainer(
        model_configs=configs,
        max_epochs=30,
        accelerator="auto",
        log_every_n_steps=1,
        enable_checkpointing=False,
        devices=1,
        test_devices=1,
    ) as trainer:
        trainer.fit_all(
            train_dataloader=train_loader,
            val_dataloader=val_loader,
            verbose=True,
        )
        trainer.test_all(dataloader=test_loader, verbose=True)

    print("\nParsing experiment metrics...")
    parser = LogParser()
    parser.discover_latest_metrics(num=1)
    parsed_runs = parser.parse_discovery()

    print("Generating split plots (Score Groups & Dataset Splits)...")
    plotter = SplitsPlotter(
        score_groups=True,
        dataset_splits=True,
    )
    saved_plots = plotter.plot(parsed_runs)

    print(f"\nGenerated {len(saved_plots)} plot(s):")
    for plot_path in saved_plots:
        print(f" -> {Path(plot_path).resolve()}")


if __name__ == "__main__":
    main()
