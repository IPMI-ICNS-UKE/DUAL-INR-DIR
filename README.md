# INR-DIR

Code accompanying the paper [Robust Multi-Scale Implicit Neural Representations for Large-Deformation Lung Registration](https://openreview.net/forum?id=Ujbvpq579C).

## Overview

This repository contains:

- a PyTorch implementation of the registration model in `src/inrdir`
- training and evaluation entry points in `scripts/run_dirlab.py` and `scripts/eval_dirlab.py`
- conversion scripts for raw DIR-Lab data in `scripts/convert_dirlab_4dct.py` and `scripts/convert_dirlab_copdgene.py`
- configuration presets for single- and dual-branch models in `src/inrdir/configs.py`

The current runner supports 4DCT and COPDGene-style data layouts and writes:

- `dirinr_dvf.nii.gz`: voxel-wise dense DVF in the original image shape
- `inr_dvf.pth`: trained INR model weights
- `tre_scores.txt`: TRE before and after registration

## Installation

Requires Python 3.10+.

```bash
uv sync
```

To enable TotalSegmentator during dataset conversion:

```bash
uv sync --extra segmentation
```

If you do not use `uv`, install the package in editable mode:

```bash
pip install -e .
```

For optional TotalSegmentator support with `pip`:

```bash
pip install -e .[segmentation]
```

## Data

Converted dataset roots can be passed at runtime with `--data-root`. Defaults are also available in [src/inrdir/configs.py](src/inrdir/configs.py) for convenience.

### Raw DIR-Lab conversion

The downstream code expects converted NIfTI data, not the original raw DIR-Lab archives. Use the conversion scripts in `scripts/` first.

DIR-Lab 4DCT:

```bash
uv run python scripts/convert_dirlab_4dct.py /path/to/raw_4dct --output-folder /path/to/converted_4dct
```

DIR-Lab COPDGene:

```bash
uv run python scripts/convert_dirlab_copdgene.py /path/to/raw_copd --output-folder /path/to/converted_copd
```

If you want to generate segmentation masks with TotalSegmentator during conversion:

```bash
uv run python scripts/convert_dirlab_4dct.py /path/to/raw_4dct --output-folder /path/to/converted_4dct --use-totalsegmentator
uv run python scripts/convert_dirlab_copdgene.py /path/to/raw_copd --output-folder /path/to/converted_copd --use-totalsegmentator
```

The converters expect the original DIR-Lab archive naming:

- 4DCT: `Case1Pack.zip`, ..., `Case10Pack.zip`
- COPDGene: `copd1.zip`, ..., `copd10.zip`

The converted case layout is:

```text
case_01/
  images/
    phase_00.nii
    ...
  landmarks_raw/
    extreme_landmarks_0.csv
    extreme_landmarks_5.csv
  metadata.yaml
  segmentations_00.nii
  ...
```

`scripts/run_dirlab.py` and `scripts/eval_dirlab.py` currently require the segmentation files. In practice, that means you should convert with `--use-totalsegmentator` for training and evaluation.

## Usage

Example:

```bash
uv run python scripts/run_dirlab.py --case 1 --config dual --dataset 4dct --data-root /path/to/converted_4dct --device 0
```

Main options:

- `--case`: case id
- `--config`: `single` or `dual`
- `--dataset`: `4dct` or `copdgene`
- `--data-root`: converted dataset root for the selected dataset
- `--4dct-path`, `--copdgene-path`: dataset-specific converted roots
- `--device`: CUDA device index
- `--output-folder`: optional output directory

To evaluate a saved INR model:

```bash
uv run python scripts/eval_dirlab.py --model-path /path/to/inr_dvf.pth --model-config /path/to/inr_dvf_config.yaml --data-root /path/to/converted_4dct --device 0
```

Evaluation uses the dataset paths saved in `inr_dvf_config.yaml`; pass `--data-root` if the converted data has moved.

## Acknowledgments

This project was informed by [IDIR](https://github.com/MIAGroupUT/IDIR). Please also credit the original authors when using ideas or components derived from that repository.

## Citation

If you use this repository, please cite:

```bibtex
@inproceedings{
gebauer2026robust,
title={Robust Multi-Scale Implicit Neural Representations for Large-Deformation Lung Registration},
author={Johannes Bastian Gebauer and Maximilian Nielsen and Frederic Madesta and Ren{\'e} Werner and Thilo Sentker},
booktitle={Medical Imaging with Deep Learning},
year={2026},
url={https://openreview.net/forum?id=Ujbvpq579C}
}
```
