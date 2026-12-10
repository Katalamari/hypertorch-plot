from pathlib import Path

import torch
from torchmetrics import Metric, MetricCollection
from torchmetrics.classification import (
    MulticlassAccuracy,
    MulticlassAUROC,
    MulticlassF1Score,
)

from hypertorch.data import (
    CoraDataset,
    DataLoader,
    LaplacianPositionalEncodingEnricher,
)
from hypertorch.node_classification import GCNClassifier
from hypertorch.train import MultiModelTrainer
from hypertorch.train.plot import LogParser
from hypertorch.train.plot import VariancePlotter
from hypertorch.types import ModelConfig


def build_classification_metrics(num_classes: int) -> MetricCollection:
    """Create a fresh MetricCollection for multi-seed node classification benchmarking."""
    metric_dict: dict[str, Metric | MetricCollection] = {
        "accuracy": MulticlassAccuracy(num_classes=num_classes, average="macro"),
        "f1": MulticlassF1Score(num_classes=num_classes, average="macro"),
        "auc": MulticlassAUROC(num_classes=num_classes, average="macro"),
    }
    return MetricCollection(metric_dict)


def main() -> None:
    num_workers = 4
    pe_features = 32
    seeds = (1, 2, 3)
    model_variants: dict[str, int] = {
        "gcn-h32": 32,
        "gcn-h64": 64,
    }

    print("Loading multiclass node-classification dataset (cora)...")
    dataset = CoraDataset(sampling_strategy="node", task="node-classification")
    num_classes = int(dataset.hdata.y.unique().numel())
    print(f"Detected {num_classes} unique class(es).")

    configs: list[ModelConfig] = []

    for seed in seeds:
        torch.manual_seed(seed)

        # Split nodes into train, val, and test (70/10/20) for this seed
        train_dataset, val_dataset, test_dataset = dataset.split(
            ratios=[0.7, 0.1, 0.2],
            node_space_setting="transductive",
            shuffle=True,
            seed=seed,
        )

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

        for variant_name, hidden_channels in model_variants.items():
            model = GCNClassifier(
                classifier_config={
                    "in_channels": in_channels,
                    "hidden_channels": hidden_channels,
                    "out_channels": num_classes,
                    "num_layers": 2,
                    "drop_rate": 0.5,
                    "graph_reduction_strategy": "clique_expansion",
                    "num_nodes": dataset.hdata.num_nodes,
                },
                lr=0.01,
                weight_decay=5e-4,
                metrics=build_classification_metrics(num_classes),
            )

            # Naming runs "{variant}_seed{seed}
            configs.append(
                ModelConfig(
                    name=f"{variant_name}_seed{seed}",
                    version="node-classification",
                    model=model,
                    train_dataloader=train_loader,
                    val_dataloader=val_loader,
                    test_dataloader=test_loader,
                )
            )

    print(f"Starting multi-seed training across {len(configs)} runs...")
    with MultiModelTrainer(
        model_configs=configs,
        max_epochs=10,
        accelerator="auto",
        log_every_n_steps=1,
        enable_checkpointing=False,
        devices=1,
        test_devices=1,
    ) as trainer:
        trainer.fit_all(verbose=True)
        trainer.test_all(verbose=True)

    print("\nParsing experiment metrics...")
    parser = LogParser()
    parser.discover_from_latest_dir(num=len(configs))
    parsed_runs = parser.parse_discovery()

    print("Generating multi-seed variance violin plots...")
    plotter = VariancePlotter()
    saved_plots = plotter.plot(
        parsed_runs,
        metric_names=["accuracy", "f1", "auc"],
    )

    print(f"\nGenerated {len(saved_plots)} plot(s):")
    for plot_path in saved_plots:
        print(f" -> {Path(plot_path).resolve()}")


if __name__ == "__main__":
    main()
