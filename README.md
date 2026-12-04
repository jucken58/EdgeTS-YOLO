# EdgeTS-YOLO

Code, configurations and data splits for the paper

> Keyuan Tang, Zhengcong Du (corresponding author), Chuanli Liu, Lianghua Wen, Fengping Sun, Rui Song, Chunlan Luo.
> *Input resolution versus a stride-4 detection head: Accuracy, latency and energy of YOLO11n-based traffic sign detection on the NVIDIA Jetson Xavier NX.* (submitted to PLOS ONE)

EdgeTS-YOLO is YOLO11n with a stride-4 detection branch, without the stride-32 head (P2–P4), trained with an NWD–CIoU box loss (α = 0.5, C = 14.26). The paper compares it on a Jetson Xavier NX (JetPack 5.1.6, TensorRT 8.5.2.2) with enlarging the input of unmodified YOLO11n.

## Main results (TT100K official test set, 45 classes)

| Model | Input (px) | mAP@0.5:0.95 (%, mean ± SD) | FP16 engine latency (ms) | Energy/inference (mJ), full / steady |
|---|---:|---:|---:|---:|
| YOLO11n | 640 | 60.00 ± 0.12 | 7.98 | 75.8 / 115.5 |
| EdgeTS-YOLO (C = 14.26) | 640 | 61.57 ± 0.78 | 13.00 | 139.3 / 190.3 |
| YOLO11n | 896 | 68.83 ± 0.12 | 13.81 | 155.6 / 217.4 |
| YOLO11n | 1024 | 71.02 ± 0.28 | 17.17 | 205.8 / 275.1 |
| P2–P4 (CIoU only) | 896 | 70.23 ± 0.37 | 23.54† | 293.3 / 369.1† |
| EdgeTS-YOLO (C = 14.26) | 896 | 69.99 ± 0.40 | 23.54 | 293.3 / 369.1 |
| EdgeTS-YOLO (C = 19.96) | 896 | 70.37 ± 0.15 | 23.54† | 293.3 / 369.1† |
| YOLO11n | 1280 | 73.68 ± 0.18 | 25.95 | 346.1 / 430.8 |

Accuracy is reported over five training seeds. Jetson results use a TensorRT FP16 engine, batch 1, at 20 W with locked clocks. Latency measures a single engine request. Energy per inference is VDD_IN power divided by engine throughput. “Full” uses the full-process power log. “Steady” uses the power sampling window aligned with timed inference.

† The 896-pixel CIoU-only and scaled-C ablations share the inference graph of EdgeTS-YOLO@896 (C = 14.26). Their table entries reuse the deployment measurements for that graph. See manuscript Table 11, S2 File, and S5 Table for details.

## Contents

| Folder | Content |
|---|---|
| `ultralytics_patch/` | Patch against Ultralytics 8.4.166 and the modified files for NWD–CIoU, coordinate attention, model parsing, and training arguments `nwd_alpha` and `nwd_c`. |
| `configs/` | Model variants, dataset YAML, and INT8 calibration YAML. |
| `data/` | Split and INT8 calibration lists and benchmark preparation scripts. |
| `training/` | Training commands and remapping of COCO-pretrained weights. |
| `evaluation/` | COCO evaluation and CCTSDB 2021 cross-dataset evaluation. |
| `deployment/` | Jetson engine builds, calibration, on-device evaluation, and measurement scripts. |
| `docs/` | Software environments and measurement protocol. |

## Reproducing

1. **Environment** Use Python 3.12, PyTorch 2.8.0 with CUDA 12.8, Ultralytics 8.4.166 and pycocotools. Apply the patch in `ultralytics_patch/`. See [ENVIRONMENT.md](docs/ENVIRONMENT.md).
2. **Data** Download TT100K (2016) and CCTSDB 2021 using the [data download guide](data/DOWNLOAD.md), then prepare the data with the scripts under `data/`.
3. **Training** Follow the [training README](training/README.md).
4. **Evaluation** See [ground-truth conversion](evaluation/make_coco_gt.py) and [COCO evaluation](evaluation/coco_eval.py).
5. **Jetson** Follow the [measurement protocol](docs/MEASUREMENT_PROTOCOL.md). Build TensorRT engines on the target device.

## Major-revision analysis

| Script | Output |
|---|---|
| [`01_aggregate_tt100k_cctsdb_s5.py`](01_aggregate_tt100k_cctsdb_s5.py) | TT100K and CCTSDB per-run metrics, statistical comparisons and INT8 calibrator summary (S5 Table). |
| [`02_neardup_highres_s4.py`](02_neardup_highres_s4.py) | Near-duplicate sensitivity across 45 runs (S4 Table). |
| [`03_bootstrap_image_scene.py`](03_bootstrap_image_scene.py) | Paired image- and scene-cluster-level bootstrap intervals (S5 Table). |
| [`04_nx_memory_power_overrun.py`](04_nx_memory_power_overrun.py) | Jetson memory, power-window alignment, and frame-deadline overruns (S2 File). |
| [`neardup_phash_20261014.py`](neardup_phash_20261014.py) | Cross-split pHash+dHash distances used in the near-duplicate sensitivity analysis. |

The analysis scripts use NumPy, pandas, SciPy, Pillow and pycocotools. Set `EDGETS_WORKSPACE` to the root of the analysis workspace, with the `experiments/` input paths referenced by the scripts. Set `EDGETS_TT100K_IMAGES` to the prepared TT100K45 `images/` directory and `EDGETS_S2_FILE` to the path of `S2_File.zip` when running script 04. The Zenodo companion package provides the input archives and `INPUT_LAYOUT_README.txt`. Run script 04 before script 01 to generate `nx_power_alignment_summary.csv`, which script 01 uses for the INT8 energy summary. Script 03 also requires locally prepared TT100K test images.

## Data and trained weights

- The [Zenodo reproducibility package](https://doi.org/10.5281/zenodo.24818264) is the access point for the two de-identified, audio-free dashcam videos, per-frame timing, and the checkpoint bundles. The reserved DOI becomes accessible when the archive is published.
- Per-frame timing is in S2 File. Reported Jetson measurements used the original experimental inputs.
- The original `edgets-yolo_640_s0.pt` deployment checkpoint is also attached to [release v1.0](https://github.com/jucken58/EdgeTS-YOLO/releases/tag/v1.0).
- Obtain TT100K and CCTSDB 2021 images and annotations from their official sources in the [data download guide](data/DOWNLOAD.md). The original dataset licences apply.

## Licence

The code is derived from Ultralytics and is released under the GNU AGPL-3.0 ([LICENSE](LICENSE)).

## Citation

See [CITATION.cff](CITATION.cff).
