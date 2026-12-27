# Rhapso

This is the official code base for **Rhapso**, a modular Python toolkit for stitching (alignment and fusion) of large-scale (100+ terabyte) microscopy datasets.

**Now supporting Zarr v3**

[![License](https://img.shields.io/badge/license-MIT-brightgreen)](LICENSE)
[![Python Version](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)
[![Documentation](https://img.shields.io/badge/docs-wiki-blue)](https://github.com/AllenNeuralDynamics/Rhapso/wiki)

> Rhapso is published on PyPI and developed by the Allen Institute.

<br>

<img width="763" height="622" alt="Rhapso interactive CLI" src="https://github.com/user-attachments/assets/4a4b3995-efca-41d5-9732-8fd671c371b7" />

<br>

## Table of Contents

- [Summary](#summary)
- [Contact](#contact)
- [Supported Features](#supported-features)
- [Get started](#get-started)
- [Try Rhapso on Sample Data](#try-rhapso-on-sample-data)
- [Quality Control](#quality-control)
- [Custom workflows and contributions](#custom-workflows-and-contributions)
- [Data loading and metadata](#data-loading-and-metadata)
- [Developers and automated pipelines](#developers-and-automated-pipelines)
- [Access Ray Dashboard](#access-ray-dashboard)
- [Parameters](#parameters)
- [Build Package](#build-package)

---

<br>

## Summary

Rhapso is a set of Python components used to register, align, and fuse large-scale images on a single machine or across a cloud-based cluster.

---

<br>

## Contact

Questions or want to contribute? [Open an issue](https://github.com/AllenNeuralDynamics/Rhapso/issues).

---

<br>

## Supported Features

- **Interest Point Detection** - DoG-based feature detection
- **Interest Point Matching** - Descriptor-based RANSAC to match feature points
- **Phase Correlation Matching** - FFT-based overlap registration for data without localisable features
- **Solver** - Align matched features between tile pairs globally
- **R2R Registration** - Align imaging rounds, generate a TPS displacement field, and warp the moving volume into the reference coordinate space
- **Affine Fusion** - Fuse tiles using generated alignments up to affine
- **Multiscale** - Generate lower-resolution image pyramids
- **Validation and Visualization Tools** - Evaluate component results and alignment quality
- **Zarr** - Zarr data as input
- **TIFF** - TIFF data as input
- **AWS** - AWS S3 input/output and Ray-based EC2 execution
- **Scale** - Tested on 130 TB of data without downsampling

---

<br>

## Get started

Use Rhapso’s interactive CLI to run image alignment, fusion, multiscale generation, and round-to-round registration.

### 1. Install the prerequisites

Install [Git](https://git-scm.com/downloads) and [uv](https://docs.astral.sh/uv/getting-started/installation/), then open a new terminal.

### 2. Clone and install Rhapso

```bash
git clone https://github.com/AllenNeuralDynamics/Rhapso.git
cd Rhapso
uv sync --python 3.11
```

### 3. Launch the CLI

**macOS / Linux**

```bash
source .venv/bin/activate
rhapso
```

**Windows PowerShell**

```powershell
.\.venv\Scripts\Activate.ps1
rhapso
```

Choose a component or workflow from the menu. The CLI guides you through execution settings, input and output locations, parameter editing, and confirmation before running.

To use Rhapso again, open a terminal in the repository, activate the environment, and run `rhapso`.

---

<br>

## Try Rhapso on Sample Data

We provide a small Z1 example, approximately 10 GB, in a public S3 bucket. Use it to explore the CLI and adapt an alignment workflow for your own data.

**Image input directory**

```text
s3://aind-open-data/HCR_802704_2025-08-30_02-00-00_processed_2025-10-01_21-09-24/image_radial_correction/
```

| Setting | Value |
| :------ | :---- |
| Image format | Zarr |
| Channel name for XML generation | `488` |

Choose your own output directory when prompted.

See [Parameters](#parameters) for guidance on the available settings.

> [!NOTE]
> Example datasets may occasionally be removed during bucket cleanup. If the dataset is unavailable, please open an issue so we can replace it.

---

<br>

## Quality Control

Rhapso combines metrics and visual QC to make parameter tuning easier. Review your results, adjust settings, and compare runs with clear visual feedback.

### Interest point alignment QC

Evaluate the complete detection, matching, and solver workflow using alignment metrics and visualizations.

<img width="100%" alt="Interest point alignment QC example 1" src="https://github.com/user-attachments/assets/87697907-e9e6-4e03-8e35-679c583e2023" />

<br>

<img width="100%" alt="Interest point alignment QC example 2" src="https://github.com/user-attachments/assets/463958a4-39f5-423a-88e9-54dea5f794dd" />

<br>

### Phase correlation alignment QC

Evaluate the phase-correlation and solver workflow using alignment metrics and image projections with pairwise links.

<img width="100%" alt="Phase correlation alignment QC with pairwise links" src="https://github.com/user-attachments/assets/53b826c9-8bb0-48d6-be6b-688e6cfa39a8" />

---

<br>

## Custom Workflows and Contributions

Need support for a different dataset, processing step, or workflow? [Open an issue](https://github.com/AllenNeuralDynamics/Rhapso/issues) to describe your use case, request help, or propose a contribution.

You can also save frequently used workflows as Python scripts with accompanying YAML parameter files.

If your workflow could help other users, consider contributing it as an example pipeline or a new CLI option.

---

<br>

## Data Loading and Metadata

For a new dataset, the main integration work is often loading the images and interpreting their spatial metadata. Different acquisition systems store image positions, rotations, and transformations in different ways.

Before running alignment, establish:

- **Image access:** file locations, storage format, resolution levels, and axis order.
- **Spatial calibration:** voxel sizes and physical units.
- **View geometry:** tile positions, rotations, transformations, channels, and timepoints.

Rhapso includes readers and XML-generation utilities for supported data layouts. Other layouts may require a reader or metadata adapter to represent the dataset correctly. Image files alone may not contain all the positioning information.

If you need help adapting your data, include a description of its storage layout and an example of its metadata when opening an issue.

---

<br>

## Developers and Automated Pipelines

Rhapso can also run directly from Python without the interactive CLI. Use the existing pipeline scripts for repeatable runs, scheduled jobs, or integration into a larger processing system.

The scripts show how to load YAML parameters, call processing components, run metrics and QC, and manage local or AWS execution.

### Run an existing pipeline

With the environment from [Get started](#get-started) activated:

1. Choose a workflow script from `Rhapso/pipelines/ray/local/` or `Rhapso/pipelines/ray/aws/`.
2. Copy an appropriate example YAML from `Rhapso/pipelines/ray/param/` and update its input paths, output paths, and processing settings.
3. Set the script’s parameter-file path to your YAML file. For AWS execution, also configure the cluster YAML and remote Python environment.
4. Run the script from the repository root.

**Fusion and multiscale — local**

```bash
python Rhapso/pipelines/ray/local/fusion_pipeline.py
```

**Fusion and multiscale — AWS**

```bash
python Rhapso/pipelines/ray/aws/fusion_pipeline.py
```

The AWS fusion example loads its configuration, starts the Ray cluster, runs `AffineFusion` followed by `MultiScale`, and includes cluster teardown.

Other workflow examples include:

- `alignment_pipeline.py`
- `ph_corr_pipeline.py`
- `aws/r2r_pipeline.py`

### Build your own workflow

Use an existing pipeline script as a starting point, or import processing classes such as `InterestPointDetection`, `PhaseCorrelation`, `Solver`, `AffineFusion`, and `MultiScale` from `Rhapso.pipelines.ray`.

Your script defines:

- The component sequence and parameter values.
- The execution environment.
- The metrics and QC steps appropriate to your workflow.

Follow the existing pipeline examples when composing these steps.

For automated runs, supply the required settings in configuration files and invoke the configured script from your scheduler or workflow system. AWS runs also require credentials and a compatible Rhapso installation on the cluster.

---

<br>

## Access Ray Dashboard

Rhapso integrates with Ray to distribute parallel processing across workers on your machine or a cloud-based cluster.

While a run is active, use the Ray Dashboard to monitor worker activity, task progress, CPU and memory usage, and worker logs.

### Local runs

Open the dashboard URL printed when Ray starts. The default is:

http://localhost:8265

### Cloud-based clusters

The dashboard runs on the cluster’s head node.

**1. Find the head node**

Find its public IP address in your cloud console.

**2. Create an SSH tunnel**

Open a separate terminal:

```bash
ssh -N -i "/path/to/key.pem" -L 8265:127.0.0.1:8265 ubuntu@HEAD_NODE_PUBLIC_IP
```

Replace the key path and IP address with your cluster’s values. Use the SSH username configured for your cluster; this example uses `ubuntu`.

**3. Open the dashboard**

Visit http://localhost:8265 in your browser.

Keep the SSH terminal open while monitoring. The dashboard is available while Ray is running.

---

<br>

## Parameters

The tables below summarize adjustable processing settings. Input paths, output paths, and execution settings are configured separately.

The examples are starting points, not minimum or maximum limits. Suitable values depend on image resolution, signal intensity, feature size, overlap, and dataset size. Workflow YAML files may add stage-specific prefixes or suffixes to these parameter names.

### Detection

| Parameter | Feature / step | What it does | Example values |
| :-------- | :------------- | :----------- | :------------- |
| `dsxy` | Downsampling | Reduces XY resolution before detection | 1, 2, 4, 8, 16 |
| `dsz` | Downsampling | Reduces Z resolution before detection | 1, 2, 4, 8, 16 |
| `min_intensity` | Normalization | Lower intensity reference for normalization | 0 |
| `max_intensity` | Normalization | Upper intensity reference for normalization | 60–65,535 |
| `sigma` | Feature scale | Controls the size of features detected at the downsampled resolution | 0.8–10.0 or higher |
| `threshold` | Peak detection | Minimum DoG response required to retain a peak; higher values retain fewer points | 0.0001–10.0 or higher |
| `median_filter` | Background filtering | Applies XY median-background filtering before detection | 0–16 |
| `combine_distance` | Point merging | Merges nearby detections | 1–32 |
| `chunks_per_bound` | Parallelism | Splits each processing bound into smaller tasks | 1–1,000 or more |
| `max_spots` | Point limit | Limits retained detections per bound; `0` disables the cap | 5,000–1,000,000 |
| `overlap_only` | Processing region | Restricts detection to overlapping image regions | true / false |

Threshold depends on intensity scaling and is not a probability constrained to 0–1.

Choose a chunk count that fits the size and shape of the processing region. More chunks reduce individual task sizes but increase scheduling overhead.

<br>

### Matching

| Parameter | Feature / step | What it does | Example values |
| :-------- | :------------- | :----------- | :------------- |
| `match_type` | Transformation model | Selects the model used to fit correspondences | rigid, affine, split-affine |
| `num_neighbors` | Descriptor construction | Number of neighbors used when constructing local descriptors | 3 |
| `redundancy` | Descriptor construction | Adds neighbor combinations for more candidate descriptors | 0–1 |
| `significance` | Descriptor filtering | Controls descriptor discrimination; larger values are stricter | 3–5 |
| `search_radius` | Spatial filtering | Maximum spatial distance for candidate correspondences | 100–600 |
| `num_required_neighbors` | Descriptor filtering | Number of neighbors required to construct a descriptor | 3 |
| `ransac_sample_size` | RANSAC | Number of correspondences sampled for each model hypothesis | 3–6 |
| `model_min_inliers` | RANSAC | Minimum inlier count required to accept a model | 10–100 |
| `inlier_threshold` | RANSAC | Geometric residual tolerance for accepting inliers | 5–30 |
| `min_inlier_ratio` | RANSAC | Minimum fraction of candidates that must support the model | 0.1–0.5 |
| `num_iterations` | RANSAC | Maximum number of model-fitting trials | 10,000 |
| `regularization_weight` | Model fitting | Controls regularization during transformation fitting | 0.0–1.0 |

<br>

### Phase Correlation

Estimate translations between overlapping images and generate correspondences for the global solver.

| Parameter | Feature / step | What it does | Example values |
| :-------- | :------------- | :----------- | :------------- |
| `method` | Correlation | Selects FFT phase correlation with NCC candidate scoring, or direct NCC search | phase, ncc |
| `window` | Windowing | Applies a Hann window to the phase-correlation surface calculation | true / false |
| `channel_mode` | Channel handling | Uses one channel, averages channels, or combines their magnitudes | single, mean, magnitude |
| `channel` | Channel selection | Zero-based channel index when using `single` mode | 0 |
| `peak_mode` | Peak refinement | Selects peak location and subpixel refinement | absolute, centroid, quadratic |
| `centroid_radius` | Peak refinement | Neighborhood radius for centroid refinement | 2 |
| `min_peak` | Quality filtering | Minimum overlap NCC score required to accept a match | 0.0–0.4 |
| `min_peak_ratio` | Quality filtering | Minimum peak ratio for ambiguity rejection; ignored by `phase` | 1.1–2.0 |
| `candidate_count` | Candidate selection | Number of phase peaks scored using NCC | 3–10 |
| `include_diagonals` | Pair generation | Includes diagonally overlapping image pairs | true / false |
| `exclusion_radius` | Peak separation | Suppresses the neighborhood around a peak when finding competing candidates | 3 |
| `max_shift` | Search bounds | Search limits in full-resolution XYZ voxels | [64, 64, 32] |
| `dsxy` | Downsampling | XY downsampling factor for correlation reads | 1, 2, 4, 8 |
| `dsz` | Downsampling | Z downsampling factor for correlation reads | 1, 2, 4, 8 |

<br>

### Solver

| Parameter | Feature / step | What it does | Example values |
| :-------- | :------------- | :----------- | :------------- |
| `run_type` | Transformation model | Selects the transformation model optimized by the solver | translation, rigid, affine, split-affine |
| `relative_threshold` | Outlier cleanup | Rejects edges above a dataset-relative residual threshold | 2.0–3.5 |
| `absolute_threshold` | Outlier cleanup | Rejects edges above an absolute residual threshold | 3.0–7.0 |
| `max_cleanup_rounds` | Outlier cleanup | Maximum number of correspondence-cleanup rounds | 0–10 |
| `min_matches` | Graph connectivity | Minimum correspondences required to retain an edge between tiles | 1–3 |
| `damp` | Optimization | Damping for iterative optimization | 1.0 |
| `regularization_weight` | Model fitting | Controls regularization during transformation fitting | 0.0–1.0 |
| `max_iterations` | Optimization | Maximum optimization iterations | 10,000 |
| `max_allowed_error` | Convergence | Error target used by the optimizer | 3–5 |
| `max_plateauwidth` | Early stopping | Stagnation window before stopping | 200 |
| `fixed_tile` | Reference frame | Anchors a selected tile during optimization | null |

<br>

### Split

| Parameter | Feature / step | What it does | Example values |
| :-------- | :------------- | :----------- | :------------- |
| `point_density` | Synthetic points | Controls synthetic point density in overlaps | 1.0 |
| `min_points` | Synthetic points | Minimum points per overlap | 20 |
| `max_points` | Synthetic points | Maximum points per overlap | 300–800 |
| `error` | Synthetic points | Adds random coordinate jitter | 0.5 |
| `exclude_radius` | Synthetic points | Controls minimum separation between points | 100–200 |
| `target_image_size` | Grid splitting | Desired split tile size in XYZ | [2500, 2500, 1700] |
| `target_overlap` | Grid splitting | Desired overlap size in XYZ | [128, 128, 128] |

<br>

### Fusion

| Parameter | Feature / step | What it does | Example values |
| :-------- | :------------- | :----------- | :------------- |
| `block_size` | Processing | Fusion block size per task in XYZ | [512, 512, 256] |
| `output_block_size` | Storage | Output Zarr chunk size in XYZ | [256, 256, 128] |
| `intensity_range` | Intensity handling | Intensity bounds used during fusion | [0, 65535] |
| `overlap_strategy` | Blending | Selects how overlapping image contributions are combined | avg_blend, lowest_view_wins, max_blend |
| `output_zarr_version` | Output format | Zarr version used for the output | 2, 3 |
| `compressor_cname` | Compression | Compression algorithm | zstd, lz4 |
| `compressor_clevel` | Compression | Compression level | 0–9 |
| `compressor_shuffle` | Compression | Shuffle filter applied before compression | noshuffle, shuffle, bitshuffle |

<br>

### Multiscale

| Parameter | Feature / step | What it does | Example values |
| :-------- | :------------- | :----------- | :------------- |
| `chunk_size` | Storage | Output chunk size in ZYX | [128, 128, 128] |
| `voxel_size` | Spatial calibration | Voxel spacing in ZYX; the CLI reads this from dataset metadata | Dataset-dependent |
| `n_lvls` | Resolution levels | Number of levels, including the base level | 6 |
| `scale_factor` | Downsampling | List of ZYX factors between levels; requires `n_lvls - 1` entries | [1, 2, 2] or [2, 2, 2] per transition |
| `base_level` | Input resolution | Existing resolution level used to build the pyramid | 0 |
| `compressor_cname` | Compression | Compression algorithm | zstd, lz4 |
| `compressor_clevel` | Compression | Compression level | 0–9 |
| `compressor_shuffle` | Compression | Shuffle filter applied before compression | noshuffle, shuffle, bitshuffle |

---

<br>

## Build Package

Build a package when distributing Rhapso to another environment, such as an AWS cluster. Building is not required for the CLI setup described in [Get started](#get-started).

From the repository root:

```bash
uv build
```

The wheel (`.whl`) and source distribution (`.tar.gz`) are written to `dist/`.

Use the wheel to install your version of Rhapso on other machines. Keep its generated filename unchanged.
