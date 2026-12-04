# EdgeTS-YOLO

Code, configurations, data splits and result tables for the paper

> Keyuan Tang, Chuanli Liu. *EdgeTS-YOLO: Accuracy, latency and energy of a P2-augmented YOLO11n traffic sign detector on the NVIDIA Jetson Xavier NX.* (submitted to PLOS ONE)

EdgeTS-YOLO is YOLO11n with a stride-4 (P2) detection branch replacing the stride-32 head (P2–P4 heads), trained with a hybrid NWD–CIoU box loss (α = 0.5). The repository also contains the complete TensorRT deployment and measurement pipeline used on a Jetson Xavier NX (JetPack 5.1.6, TensorRT 8.5.2): FP32/FP16/INT8 engines, the group-wise INT8 sensitivity analysis, end-to-end video timing and power measurement.

Trained weights, all prediction files and the raw Jetson logs are archived separately on Zenodo: <https://doi.org/10.5281/zenodo.24818264> (reserved DOI for the major-revision archive; resolves after publication).

## Main results (TT100K, 45 classes, official test set)
| Model | mAP@0.5:0.95 (%) | mAP@0.5 (%) | Params (M) | Jetson FP16 latency (ms) | Energy / inference (mJ) |
|---|---|---|---|---|---|
| YOLO11n (5 seeds) | 60.00 ± 0.12 | 79.11 ± 0.17 | 2.59 | 7.97 | 81.3 |
| EdgeTS-YOLO (5 seeds) | 61.57 ± 0.78 | 80.43 ± 0.89 | 1.95 | 12.99 | 148.7 |

Jetson Xavier NX, 20 W mode with jetson_clocks, TensorRT FP16, batch 1, 640 × 640. All tables of the paper are in `results/tables/` (see `results/README.md`).

## Repository layout
| Folder | Content |
|---|---|
| `ultralytics_patch/` | Patch against Ultralytics 8.4.166 (`edgets_ultralytics-8.4.166.diff`) and the 6 modified files: NWD–CIoU loss (`utils/loss.py`), coordinate attention modules evaluated in the ablation (`nn/modules/coordatt.py`), model parser and new training arguments (`nwd_alpha`, `nwd_c`). `CHANGES.md` documents every change and its verification. |
| `configs/` | Model YAMLs (`yolo11n-p2p4.yaml` = EdgeTS-YOLO; others = ablation variants), dataset YAML, INT8 calibration YAML. |
| `data/` | Exact split lists (train / val / test image IDs, six train/test duplicates removed from training, 500-image INT8 calibration list), class list, size statistics, TT100K and CCTSDB preparation scripts. Images are **not** redistributed (see `data/README.md`). |
| `training/` | Training commands (`commands.md`), pretrained-weight remapping (`make_init_weights.py`) and the queue scripts exactly as run. |
| `evaluation/` | COCO evaluation (pycocotools), ground-truth conversion, CCTSDB 2021 cross-dataset evaluation. |
| `deployment/` | Jetson scripts: engine building (FP32/FP16/INT8, calibrators, per-group FP16 constraints), on-device accuracy, trtexec + tegrastats benchmarking, INT8 sensitivity (S2), video end-to-end timing, power modes, PyTorch latency. |
| `figures/` | Code that produced Figs 1–7. |
| `results/tables/` | CSV source of every table in the paper. |
| `docs/` | Software environments and the measurement protocol. |

## Reproducing
1. **Environment** (training): Python 3.12, PyTorch 2.8.0 + CUDA 12.8, `pip install ultralytics==8.4.166 pycocotools`, then apply the patch inside the installed package or a source checkout:
   `cd <ultralytics-8.4.166 source root> && patch -p1 < ultralytics_patch/edgets_ultralytics-8.4.166.diff` (or copy `ultralytics_patch/modified_files/ultralytics/` over the package). See `docs/ENVIRONMENT.md`.
2. **Data**: download TT100K (2016) and CCTSDB 2021 from their official sources and run `data/scripts/prepare_tt100k.py` and `data/scripts/prepare_cctsdb_test.py`; the resulting splits must match `data/splits/*.txt`.
3. **Training**: `training/commands.md` (300 epochs, no early stopping, seeds 0–4 for YOLO11n and EdgeTS-YOLO), e.g.
   `yolo detect train model=configs/models/yolo11n-p2p4.yaml pretrained=<init.pt> data=configs/TT100K45.yaml nwd_alpha=0.5 nwd_c=14.26 seed=0 ...`
4. **Evaluation**: `evaluation/eval_test_all.sh` and `evaluation/coco_eval.py` (imgsz 640, batch 1, conf 0.001, NMS IoU 0.7).
5. **Jetson**: `deployment/` (see `docs/MEASUREMENT_PROTOCOL.md`). Engines must be built on the target device.

Scripts are provided as they were run; absolute paths of the authors' machines were replaced by variables such as `${EXP}`, `${BASE}` and `${DATA_ROOT}`.

## Data not included
- TT100K and CCTSDB 2021 images and annotations: obtain from the official sources (licences of the datasets apply).
- The two dashcam videos used for timing (Table 9, Table 10) and Fig 7 contain identifiable information and are available from the corresponding author on reasonable request.

## Licence
The code is derived from Ultralytics (AGPL-3.0) and is released under the **GNU AGPL-3.0** (`LICENSE`). Tables and documentation may be reused with attribution to the paper.

## Citation
See `CITATION.cff` (to be updated after publication).

## Major-revision analysis

The additional scripts cover per-run metrics and uncertainty, near-duplicate sensitivity, the image/scene bootstrap, and Jetson memory, power alignment, and deadline overruns. Run them from the analysis workspace root or set `EDGETS_WORKSPACE` to a workspace containing the required `experiments/` input layout. These scripts use `numpy`, `pandas`, `scipy`, `Pillow`, and `pycocotools`. The source paths in each script identify the expected input files.

Set `EDGETS_TT100K_IMAGES` to the local TT100K45 `images` directory for the image-based analyses. Obtain TT100K from its official source and prepare the study split before running these analyses. Set `EDGETS_S2_FILE` to the extracted path of the deposited `S2_File.zip` to use its per-frame CSVs in script 04. The supplementary tables and analysis output tables provide the reported results directly.
