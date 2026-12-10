# Plotting

HyperTorch provides lightweight utilities to inspect, parse, and visualize training metrics logged across experiments. 
The visualization pipeline centers around three primary components:

* **`LogParser`**: Scans the experiment logging tree (default: `hypertorch_logs/`), discovers experiment runs, and reshapes raw CSV metric logs into a tidy `ParsedMetrics` container.
* **`ParsedMetrics`**: Stores the tidied DataFrames, alongside metric names and experiment metadata.
* **`Plotter`**: Abstract base class for chart generation from `ParsedMetrics`. Currently implemented via `LinePlotter`, `ScatterPlotter`, `BarChartPlotter`, `ConfusionMatrixPlotter`, `CurveGraphPlotter`, `HeatmapPlotter`, `RadarPlotter`, `VariancePlotter`, `SplitsPlotter`.

!!! note "Optional Dependencies"
    Plotting requires `matplotlib`. Install it with:
    ```bash
    pip install "hypertorch[plotting]"
    ```

---

## Basic Plot Generation

Initializing `LogParser` validates and points to the base logging directory (default: `hypertorch_logs/`).

To plot the most recent experiment run, discover it via `discover_latest_metrics(num=1)`, parse the queued runs with `parse_discovery()`, and render the curves using `LinePlotter`:

```python
from hypertorch.train.plot import LinePlotter, LogParser

# Initialize parser and plotter
parser = LogParser()
plotter = LinePlotter()

# Locate the most recent metrics file and parse it
parser.discover_latest_metrics(num=1)
metrics = parser.parse_discovery()[0]

# Generate line plots directly from the parsed metrics
plotter.plot(metrics)
```

By default, plots are saved to an isolated `plots/` subdirectory inside the experiment folder:

```text
hypertorch_logs/
└── experiment_*/
    ├── <model_name>/
    └── plots/
        ├── LinePlot_loss_0.png
        └── LinePlot_accuracy_0.png
```

---

## Plotter Types


### LinePlotter

Requires a x_col (Prefers Epoch over Step) and 1 metric, will map the test, val and train values over each step of the Epoch. A new image will be created for each metric.
When comparing metrics from multiple sources, each source will be automatically assigned a different colour, and lines related to the same source will have the same hue.

### ScatterPlotter.

Requires at least 2 metrics. Will map a scatter plot for each unique combination of metrics found, separating val and train values. Each image generated will have multiple plot quadrants with the same starting metric.
When comparing metrics from multiple sources, each source will be automatically assigned a different colour. 

### BarChartPlotter

Requires at least 1 metric and 2 parsed CSV source files. Will create a barchart for each metric shared by the given sources and one final column chart comparing all metrics from all sources.

### RadarPlotter

Similarly to `BarChartPlotter`, it requires at least 3 metric and 1 parsed CSV source file. Will create a radar plot mapping all metrics as axes to compare the sources.

### ConfusionMatrixPlotter

Requires the fp, fn, tp, tn metrics. Will map the confusion matrix of the source, accommodating for multiple classes.
When given multiple CSVs, it will create a matrix for each CSV given.

### CurveGraphPlotter

Evaluates binary classification performance and probability calibration on the `test` split (falling back to `val` if `test` is unavailable). Generates one image per enabled curve type. When comparing multiple parsed CSV sources, all runs are overlaid on the same chart with distinct colours.

On instatiation, it requires specifing which curve to map. 

All options default to `False`; at least one must be set to `True` or initialization will raise a `ValueError`:

* `roc`: Receiver Operating Characteristic (ROC) curve.
    * **Requires** a complete set of `tp_t{i}`, `fp_t{i}`, `tn_t{i}`, `fn_t{i}`
* `pr`: Precision-Recall (PR) curve.
    * **Requires** a complete set of `tp_t{i}`, `fp_t{i}`, `tn_t{i}`, `fn_t{i}`
* `det`: Detection Error Tradeoff (DET) curve.
    * **Requires** a complete set of `tp_t{i}`, `fp_t{i}`, `tn_t{i}`, `fn_t{i}`
* `toc`: Total Operating Characteristic (TOC) curve.
    * **Requires** a complete set of `tp_t{i}`, `fp_t{i}`, `tn_t{i}`, `fn_t{i}`
* `cumulative`: Cumulative curve.
    * **Requires** a complete set of `tp_t{i}`, `fp_t{i}`, `tn_t{i}`, `fn_t{i}`
* `calibration`: calibration diagram.
    * **Requires** a binned calibration `cal_conf_{b}` and `cal_acc_{b}`
    * Optional `ece` and `cal_count_{b}`
* `residuals`: Calibration residuals plot.
    * **Requires** a binned calibration `cal_conf_{b}` and `cal_acc_{b}`
    * Optional `cal_count_{b}`

### VariancePlotter

Requires an `x_col` (prefers Epoch over Step), at least 1 metric, and multiple runs (seeds) per model. Will group runs belonging to the same model and map the mean curve along with a shaded variance/standard deviation band across epochs. A new image will be created for each metric.
When comparing multiple models, each model group will be automatically assigned a different colour.

### SplitsPlotter

Requires at least 1 metric logged across multiple splits (`train`, `val`, `test`). Will separate and compare the values across splits for each metric, making it easy to inspect differences between training and evaluation performance.
When comparing metrics from multiple sources, each source will be automatically assigned a different colour.

### HeatmapPlotter

Requires at least 1 metric and parsed sources containing both `model_name` and `dataset` metadata (raises a `ValueError` if either is missing or `"Not-Specified"`). Evaluates on the `test` split (falling back to `val` if `test` is unavailable) and is meant for cross-dataset benchmarks with at least 2 datasets. Will create a grid of Model x Dataset heatmaps—one panel per metric—aggregating multiple runs of the same model and dataset into their mean and standard deviation.

On instantiation, it accepts the following optional settings:

* `normalize_columns` (default `True`): scales cell colour intensity per dataset column rather than across the entire grid.
* `show_std` (default `True`): displays `±std` beneath the mean whenever multiple runs exist for the same model and dataset.
* `lower_is_better`: metric substrings where lower values are better, inverting the colour scale so brighter cells always indicate better performance (defaults to `loss`, `ece`, `brier`, `mae`, `rmse`, `fnr`, `fpr`).

---

## Plotter Expanded


### Comparison Plotting
The `plot()` function can accept a sequence of ParsedMetrics instead of a single one. When multiple ParsedMetrics are given like this, the result will comparison plot - both ParsedMetrics' metrics will be mapped on each plot image in order to visualize both at the same time.

```python
from hypertorch.train.plot import LinePlotter, LogParser

# Initialize parser and plotter
parser = LogParser()
plotter = LinePlotter()

# Locate the most recent 3 runs and parse them
parser.discover_latest_metrics(num=3)
metrics = parser.parse_discovery()

# Generate line plots directly from the parsed metrics
plotter.plot(metrics)
```


### Selective Plotting (Filtering Metrics)
If you only want to visualize specific curves, the `plot()` function can filter them with the `metric_names=[]` argument:

```python
# When wishing for only certain metrics:
saved_plots = plotter.plot(metrics, metric_names=["loss", "f1"])
```

---


### Custom Plotting Directory
Override the destination directory or toggle the creation of the `plots/` subfolder using keyword arguments:

```python
# Save directly into custom_dir/ without creating a plots/ subfolder
saved_plots = plotter.plot(
    metrics,
    output_dir="custom_dir",
    create_subfolder=False,
)
```

---

## LogParser Functions
### Discovery & Batch Parsing
`LogParser` maintains an internal queue (`directory_paths`) mapping discovered run folders to their metric files without performing redundant filesystem scans during parsing.


### Discovering Recent Runs
Queue the latest **N** runs across all experiment folders using `discover_latest_metrics(num=N)`:

```python
parser = LogParser()
# Find the latest 3 metrics.csv files
parser.discover_latest_metrics(num=3)

for metrics in parser.parse_discovery():
    plotter.plot(metrics)
```

Another way to discover recent runs is to use `discover_from_latest_dir(num=N)`, which finds all the metrics files in the latest $N$ dirs:

```python
parser = LogParser()
# Find the metrics.csv in the latest folder
parser.discover_from_latest_dir(num=1)
```


### Discovering Runs by Folder Name
Queue all subdirectories containing metric logs within a specific experiment folder using `discover_directory()`:
```python
parser = LogParser()

# Queue all runs inside 'hypertorch_logs/experiment_3'
parser.discover_directory("experiment_3")

for metrics in parser.parse_discovery():
    plotter.plot(metrics)
```


### Direct Path Parsing
If you already know the folder or CSV file you want to inspect, `parse_path()` parses it directly while updating the cache:

```python
parser = LogParser()

# Parse all runs from a directory
metrics = parser.parse_path("experiment_3/mlp/version_0")
plotter.plot(metrics)

# Or parse directly from an explicit CSV file
metrics = parser.parse_path("experiment_3/mlp/version_0/metrics.csv")
plotter.plot(metrics)
```


##  # Switching the Base Directory
To retarget `LogParser` to another root directory without losing previously discovered runs, use `move_base_dir()`:

```python
parser = LogParser("hypertorch_logs")
parser.discover_directory("experiment_1")

# Move base directory to a new location (validates existence immediately)
parser.move_base_dir("archived_logs")
parser.discover_directory("experiment_old")

# parse_discovery() now parses runs from both locations
all_metrics = parser.parse_discovery()
```