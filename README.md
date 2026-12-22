# FMA: Fourier-Modality Attention for RGB-guided thermal super-resolution

Official code for

> Wei Wei. **Measuring and Controlling Cross-Modal Texture Leakage in RGB-Guided Thermal
> Super-Resolution.** *Pattern Recognition*, 186, 115505, 2027.
> https://doi.org/10.1016/j.patcog.2026.115505

![RGB texture leakage on LLVIP](docs/leakage_example.png)

*RGB texture leakage in zero-shot x4 thermal super-resolution (LLVIP). Plate and grille texture is
prominent in the RGB guidance but weak or absent in the thermal ground truth. LapGSR-repro (our
reproduction) transfers it into the output; FMA-Refined does not. A pronounced scene is shown;
the paper quantifies the effect over all 3,463 images.*

![FMA architecture](docs/fma_architecture.png)

*FMA architecture. FMA-Core is the output without post-processing; FMA-Refined adds the optional
refinement.*

The repository contains

- the FMA model (FMA-Core and FMA-Refined) and its three-stage training procedure,
- the configurations of all architecture, gate and loss ablations reported in the paper,
- the leakage/fidelity protocol used to measure cross-modal texture leakage on LLVIP and
  M3FD (zero-shot),
- the file lists of the KAIST training, validation and test partitions used in the paper
  (`splits/`).

Pretrained weights are not included. They are available from the author on reasonable
request for academic research, as stated in the paper (see Contact).


## Installation

```bash
git clone https://github.com/weiwei123456-pro/FMA-Thermal-Image-SR.git FMA
cd FMA
pip install -r requirements.txt
```

Install a PyTorch build that matches your CUDA version first (see pytorch.org).
`requirements.txt` pins the versions the release was run with (Python 3.10, PyTorch 2.9.0,
CUDA 12.8, NVIDIA RTX 5070).


## Repository layout

```
train.py                  training entry point
configs/                  one file per trained model (see the table below)
src/fma/                  FMA network (model.py) and model factory (build_model.py)
src/dataset/              KAIST dataset with on-the-fly LR degradation, data loaders
src/losses/               training objective (complete_loss.py and its terms)
src/trainer/              three-stage training:
  training_loop.py          run setup, epoch loop, resume
  stages.py                 stage schedule and the per-stage settings (lr, scheduler, loss weights)
  train_epoch.py            one training epoch
  validation.py             validation, test evaluation
  best_models.py            per-stage best-model tracking
  checkpoint.py             best / final checkpoints and the resume state
  logger.py, reporting.py   CSV/JSONL logs, console reports
src/utils/                metrics and environment helpers
export_float_outputs.py   inference that exports float outputs for the leakage protocol
eval_align.py             per-image affine intensity alignment shared by all methods
evaluate_kaist_test.py    evaluation of a checkpoint on the KAIST test split
docs/                     figures of this README (from the paper; images: LLVIP)
splits/                   file lists of the KAIST partitions used in the paper
leakage_analysis.py       leakage/fidelity metrics and paired bootstrap comparisons
tools/make_lr_inputs.py   LR inputs for LLVIP / M3FD with the training degradation
tools/filter_m3fd.py      M3FD evaluation subset (283 images)
```


## Data

### KAIST (training and in-domain test)

Training reads HR thermal and RGB images and generates the LR thermal input on the fly
(Gaussian blur, area downsampling, Gaussian noise; fixed blur and noise for validation and
test). Arrange the data as

```
data/KAIST/
  train/  RGB/  HRIR/
  val/    RGB/  HRIR/
  test/   RGB/  HRIR/
```

RGB and HRIR images are paired by identical file names. `data_root` in
`configs/fma_refined.py` points to `data/KAIST`.

**Partitions.** `splits/train.txt`, `splits/val.txt` and `splits/test.txt` list the file
names of the 10,000 / 3,000 / 3,000 image pairs used in the paper; they define the
partition completely. The partition was drawn at random frame by frame from KAIST sets
00-05: all three parts contain frames of the same 25 videos, and every test frame has a
training frame of the same video at most 23 frames away (median 2 frames; for 1,111 of the
3,000 test frames an adjacent frame is in the training part). Absolute in-domain scores on
this partition therefore describe the reconstruction of scenes seen during training at
neighbouring instants and are optimistic; all methods in the paper were trained and
evaluated on the same partition. The zero-shot LLVIP and M3FD evaluations do not share
this property.

### LLVIP and M3FD (zero-shot evaluation)

Download the datasets from their original sources. Generate the LR inputs with exactly the
validation/test degradation used during training:

```bash
python tools/make_lr_inputs.py --input_dir data/LLVIP/test/HRIR --output_dir data/LLVIP/test/lrir_real
python tools/make_lr_inputs.py --input_dir data/M3FD/Ir --output_dir data/M3FD/lrir_real
```

For M3FD, keep only the images whose LR size is divisible by 8 (283 images):

```bash
python tools/filter_m3fd.py --ir_dir data/M3FD/Ir --rgb_dir data/M3FD/Vis --lr_dir data/M3FD/lrir_real
```

This copies the kept images into `Ir_clean/`, `Vis_clean/` and `lrir_real_clean/`.


## Training

```bash
python train.py --config configs.fma_refined --seed 88888 --scale 4
```

An interrupted run continues with

```bash
python train.py --config configs.fma_refined --seed 88888 --scale 4 --resume
```

which reads `last.pth` of the run (written at the end of every epoch) and produces the same
result as an uninterrupted run. The configuration must be the one of the interrupted run;
`--resume` refuses to continue otherwise.

Unless stated otherwise, the models in the paper are trained at scale x4 with seed 88888 (seeds
66666 and 99999 are the additional seeds of the multi-seed analysis; Section S14 of the
supplementary material also reports x8 and x16). Training runs 150 epochs in three stages
(60 / 60 / 30). Outputs are written to `<log_dir>/fma_complete_seed<seed>_scale<scale>/`:

| file | content |
|---|---|
| `best.pth` | checkpoint with the highest validation PSNR over the whole run; this is the checkpoint reported in the paper |
| `best_psnr_stage{1,2,3}.pth` | best checkpoint of each stage |
| `best_<metric>_stage{1,2,3}.pth` | best weights of each stage for the other tracked metrics |
| `last.pth` | resume state at the end of the latest epoch |
| `checkpoint_epoch_0150.pth` | state after the last epoch |
| `*_train_log.csv`, `*_detailed_loss.csv`, `*_train_log.jsonl`, `rho_beta.csv` | per-epoch logs |

| config | model in the paper |
|---|---|
| `configs.fma_refined` | FMA-Refined (M4, L5) |
| `configs.fma_core` | FMA-Core (M3) |
| `configs.sf_core` | spatial fusion, no post-processing (M1) |
| `configs.sf_refined` | spatial fusion with post-processing (M2) |
| `configs.ablation_phase_gate_only` | gate ablation: amplitude gate disabled |
| `configs.ablation_amp_gate_only` | gate ablation: phase gate disabled |
| `configs.ablation_no_hf_gates` | gate ablation: No HF gates |
| `configs.ablation_wo_eag` | loss ablation: w/o L_EAG (L4) |
| `configs.ablation_wo_div` | loss ablation: w/o L_div (L6) |
| `configs.ablation_wo_freq_hf` | loss ablation: w/o L_freq^HF (L7) |

Every variant is derived from `configs/fma_refined.py` and differs only in the settings
listed in its docstring. Every setting the code reads must be present in the configuration:
there are no built-in defaults, and a missing or misspelled entry stops the run with an
error instead of silently falling back to a default value.


## Evaluating a checkpoint on the KAIST test split

```bash
python evaluate_kaist_test.py --config configs.fma_refined --data_root data/KAIST \
    --ckpt checkpoints/fma_refined/fma_complete_seed88888_scale4/best.pth
```

The script loads the checkpoint strictly into the network of the given configuration and
evaluates it with the test loader and metrics of the final test in `train.py`. That final
test uses the weights after the last epoch (`checkpoint_epoch_0150.pth`), not `best.pth`.
Several checkpoints can be passed to `--ckpt` at once.
Values obtained with this script from the paper's checkpoints (seed 88888, `best.pth`, RTX 5070);
they agree with Table 1 of the paper, which truncates them:

| model | PSNR (dB) | SSIM | MS-LMAE 8 / 16 / 32 | MRIE (%) | LapVar |
|---|---|---|---|---|---|
| FMA-Refined | 38.642916 | 0.938168 | 0.005838 / 0.004311 / 0.003007 | 7.926007 | 11.361459 |
| FMA-Core | 38.498287 | 0.946742 | 0.005522 / 0.004011 / 0.002711 | 7.911123 | 8.645092 |


## Leakage/fidelity protocol

The protocol compares high-frequency residuals (Gaussian high-pass, sigma = 2) of the
reconstruction, the RGB guide (luminance) and the thermal ground truth on affine-aligned
float outputs.

- Leakage mask: strong RGB edges (85th percentile) where the thermal ground truth is
  smooth (below its 50th percentile). Within it: leakage correlation
  |corr(SR_hf, RGB_hf)| and leakage energy.
- Structured mask: strong ground-truth edges (85th percentile). Within it: fidelity
  correlation corr(SR_hf, GT_hf) and fidelity ratio.
- Images whose mask has fewer than 256 pixels are excluded from that metric. Methods are
  compared with paired bootstrap intervals.

**Step 1: export float outputs.** Run every model on the same folders. The
`--post_mode` and `--gate_mode` options must match the checkpoint.

```bash
# FMA-Refined
python export_float_outputs.py --mode folder \
    --rgb_dir data/LLVIP/test/RGB --ir_lr_dir data/LLVIP/test/lrir_real --ir_hr_dir data/LLVIP/test/HRIR \
    --ckpt_path checkpoints/fma_refined/fma_complete_seed88888_scale4/best.pth \
    --output_dir outputs/llvip/FMA_Refined \
    --post_mode full --gate_mode full \
    --norm_eval --export_leakage_float --no_sharpen --no_lpips

# FMA-Core
python export_float_outputs.py --mode folder \
    --rgb_dir data/LLVIP/test/RGB --ir_lr_dir data/LLVIP/test/lrir_real --ir_hr_dir data/LLVIP/test/HRIR \
    --ckpt_path checkpoints/fma_core/fma_complete_seed88888_scale4/best.pth \
    --output_dir outputs/llvip/FMA_Core \
    --post_mode no_post --gate_mode full \
    --norm_eval --export_leakage_float --no_sharpen --no_lpips
```

| checkpoint | `--post_mode` | `--gate_mode` |
|---|---|---|
| FMA-Refined | `full` | `full` |
| FMA-Core | `no_post` | `full` |
| amplitude gate disabled | `full` | `no_amp` |
| phase gate disabled | `full` | `no_phase` |
| No HF gates | `full` | `no_gate` |

Each output folder receives `float_raw/` and `float_aligned/` (float32 `.npy`, one per
image) and `metrics_summary.csv`. Outputs of other methods can be added to the comparison
as long as they are saved in the same format.

**Step 2: leakage analysis.**

```bash
python leakage_analysis.py \
    --rgb_dir data/LLVIP/test/RGB --gt_dir data/LLVIP/test/HRIR \
    --methods FMA_Core=outputs/llvip/FMA_Core/float_aligned \
              FMA_Refined=outputs/llvip/FMA_Refined/float_aligned \
    --out_dir results/leakage_llvip --reference FMA_Core \
    --sigma 2 --rgb_pct 85 --gt_low_pct 50 --gt_high_pct 85 \
    --min_pixels 256 --bootstrap 10000 --seed 2026
```

This writes one per-image CSV per method, `hf_leakage_summary.csv` and
`paired_comparisons.csv` (differences against `--reference`). For M3FD, use the `_clean`
folders.

The affine alignment fits a gain and an offset to the ground truth of each image
(`eval_align.py`). It is an evaluation-only oracle that removes dataset-level intensity
differences between sensors and must be applied identically to all methods.


## Reproducibility notes

- Compared with the code used for the paper, comments and messages were translated, the
  training loop was split into modules, code paths that no configuration of the paper
  enables were removed (early stopping, progressive unfreezing, learning-rate warm-up,
  starting at a later stage, torch.compile), every setting became a required configuration
  entry, errors stop the run instead of being skipped, and `--resume` was made exact. The
  training procedure and all settings of the paper are unchanged. Training on GPUs is not
  bit-wise deterministic; a retrained model should be compared with the spread over the
  three seeds reported in the paper.
- The release was checked against the code used for the paper. Short three-stage runs of
  FMA-Refined and FMA-Core on a small synthetic data set (CPU, same seed) gave bit-identical
  final weights with both code versions, and an interrupted run continued with `--resume`
  gave the same weights as an uninterrupted one. The paper's checkpoints load without missing
  or unexpected parameters and reproduce the KAIST values listed above.
  `tools/make_lr_inputs.py` regenerates the 3,463 LLVIP inputs used in the paper pixel for pixel.
  The zero-shot LLVIP evaluation of FMA-Core with `export_float_outputs.py` and
  `leakage_analysis.py` reproduces the paper's PSNR (29.093146 dB), SSIM (0.873616), leakage
  correlation (0.016957, reported as 0.0170), leakage energy (0.002551), fidelity correlation
  (0.502761) and fidelity ratio (0.406383).
- The paper reports MACs measured with thop (73.89G for FMA-Refined at 480x640). The console
  output of `train.py` prints this number and also FLOPs (2 x MACs plus an analytic estimate
  for the FFTs), which are therefore larger.
- Crop position and degradation parameters of a training image are drawn from a generator seeded
  with the run seed plus the image index, so they are the same in every epoch. The noise generation reseeds the
  global PyTorch generator from which the shuffling order is drawn (`num_workers=0`), so many
  epochs also visit the images in the same order. All models trained with this code for the
  paper were trained this way; it is kept.
- Unpaired files now stop the run: the original loader used the HR thermal image as guidance if
  a split contained no matching RGB image at all. This case did not occur in the paper, where
  all 10,000 / 3,000 / 3,000 images have an RGB partner.
- In stage 2 the warm-up of the frequency and RGB-guided loss terms compounds over the first
  three epochs (factors 1/3, 2/3, 1), so from the third epoch on these terms stay at 2/9 of
  their configured stage-2 weight. All models in the paper were trained this way;
  `stage_loss_weights` in `src/trainer/stages.py` keeps it.
- Two values in Section S1 of the supplementary material differ from this code, which produced
  all reported results. The effective stage-2 weight of the high-frequency loss is 5.33e-3 in
  epoch 61 and 3.55e-3 in epochs 62-120 (stated: 1.6e-2), and the cutoff of the low-frequency
  loss is 0.20 in stage 3 (stated: 0.15 throughout).
- Mixup is applied to 30% of the training batches in all stages, except in the first three
  epochs of stage 2. The paper does not mention it; all models trained with this code for the
  paper were trained this way.
- The training loss contains a small parameter penalty that the paper does not list:
  0.001 * mean(max(|p| - 2, 0)) on the raw residual-scale parameters and
  0.0001 * mean(max(|p| - 10, 0)) on the raw gate parameters (`gate_regularization_loss` in
  `src/losses/complete_loss.py`). Gradients of the upsampling tail are also clamped to +-1
  element-wise before the global norm clipping. Both were present in the training code of the paper.
- At each stage switch the best-PSNR weights of the previous stage are loaded. They include
  the bypass ratio of the two post-processing modules, so the stage-1 value (0.5) holds for
  the whole run although the stage switch sets a new value first. All models in the paper
  were trained this way; it is kept.
- `last.pth` holds everything an uninterrupted run carries into the next epoch (weights,
  optimiser, scheduler, stage, best-model trackers, random-number-generator states), and
  log rows written after it by an interrupted epoch are removed on resume.
- `export_float_outputs.py` builds the network with the architecture of
  `configs/fma_refined.py`; `--post_mode` and `--gate_mode` select the variant.


## Citation

```bibtex
@article{wei2027fma,
  author  = {Wei, Wei},
  title   = {Measuring and Controlling Cross-Modal Texture Leakage in {RGB}-Guided Thermal Super-Resolution},
  journal = {Pattern Recognition},
  volume  = {186},
  pages   = {115505},
  year    = {2027},
  doi     = {10.1016/j.patcog.2026.115505}
}
```


## Contact

Requests for the pretrained weights or a commercial licence, as well
as questions about the code: please open an issue on this repository.


## License

This code is released under the PolyForm Noncommercial License 1.0.0 (see `LICENSE.md`).
Academic and other noncommercial use is permitted. The FMA method is the subject of a
pending Chinese patent application (CN 122335546 A); commercial use requires a separate
licence from the author (see Contact).
