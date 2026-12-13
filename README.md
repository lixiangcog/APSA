# APSA

**State-Aware Continual Test-Time Adaptation via Anatomical Prior Guidance for Medical Image Segmentation**

Anatomical Prior-guided Selection and Adaptation (APSA) makes two decisions for
each incoming scan or image. Which segmentation should be returned now? Which
model state should the next input inherit? A useful mask can still come from an
update that should be reverted.

[Reproducibility](#reproducibility) · [Results](#results) · [Setup](#setup) · [Cardiac MRI](#cardiac-mri) · [Prostate MRI](#prostate-mri) · [Fundus segmentation](#fundus-segmentation)

![Comparison of source-only inference, model and prompt adaptation, and APSA](assets/apsa_overview.png)

*The three tasks are independent online settings. A and S illustrate anatomy awareness
and update safeguards qualitatively. They do not measure clinical safety.*

## Method

1. **Construct anatomical evidence** from source predictions, patient-specific
   localization maps or retinal geometry, depending on the task.
2. **Anatomical-prior-guided learning (APL)** uses this evidence to constrain
   the online update.
3. **Multi-cue reliability estimation (MRE)** compares candidate segmentations
   for the current input.
4. **Risk-aware parameter reversion (RPR)** determines which parts of the
   updated state persist. The timing of this decision depends on the task.

| Task | Adaptation unit | Current output and retained state |
| --- | --- | --- |
| Cardiac MRI | Up to 10 consecutive 2D slices | MRE selects the mask. RPR can restore batch normalization (BN) affine parameters, Adam and random generator states without changing that mask. |
| Prostate MRI | One 3D volume | RPR can substitute the pre-update or source prediction before case-level MRE. Rejection restores the student, exponential moving average (EMA) teacher and teacher momentum while retaining Adam state. |
| Fundus OD/OC | One image | RPR retains or restores the Fourier prompt. MRE then compares the retained prediction with the EMA prediction. Memory, Adam and the AdaBN counter persist. |

Online adaptation, selection and retention use fixed settings without target
annotations. The evaluation loaders also read labels for scoring. The manuscript
describes the target domains and lists used during development in Section 4.1.

## Reproducibility

This repository includes the APSA implementations, configurations and launch
scripts for all three tasks. It excludes datasets, model weights and
patient-specific maps.

All benchmark scores in Tables 1–4 require external code, data, reference
masks and source checkpoints. The table below lists the resources for each task.

**Prostate MRI (Table 3).** The public runner updates normalization parameters,
feature prompts and the data adapter. The full APSA configuration used for
Table 3 also updated a rank-64 adapter with its own optimizer group. The
public runner omits that component, so it cannot reproduce the full Table 3
experiment.

| Manuscript | APSA entry point | Resources and evaluation steps |
| --- | --- | --- |
| Tables 1–2 · Cardiac MRI | [Cardiac runner](configs/run_cardiac.sh) | Use A3-TTA, preprocessed M&Ms slices and the domain A checkpoint. Evaluate ASSD on the nominal 1 mm grid. |
| Table 3 · Prostate MRI | [Reduced prostate runner](configs/run_prostate.sh) | Use an APSA-compatible PASS checkout, the RUNMC checkpoint and five target sites. Run the [map generator](apsa/prostate/generate_biomedclip_priors.py) with BiomedCLIP and set `CLIP_PRIOR_ROOT`. Evaluate HD95 separately on selected masks using each scan’s native voxel spacing. |
| Table 4 · Fundus | [Fundus runner](configs/run_fundus.sh) | Use VPTTA’s OPTIC environment, optic-disc crops, ordered target lists and the five corresponding source checkpoints. |

The task sections below describe the interfaces, input formats and commands.
Repeating the baseline comparisons also requires the respective baseline
implementations.

The reported results are from the manuscript. Selected components of this release have been tested using synthetic data.

## Results

Mean Dice similarity coefficient (DSC, %) reported in the manuscript.
Gains are percentage points over source-only inference.

| Task | Source only | Comparator | APSA | Gain | Reference |
| --- | ---: | ---: | ---: | ---: | --- |
| Cardiac M&Ms | 69.72 | A3-TTA 79.23 | **80.37** | +10.65 | Table 1 |
| Multi-site prostate MRI (full model) | 72.36 | PASS 77.14 | **80.37** | +8.01 | Table 3 |
| Fundus optic disc and cup | 66.06 | VPTTA 71.93 | **74.48** | +8.42 | Table 4 |

- **Cardiac** — Average LV, MYO and RV within each slice, then pool all 4,091
  slices. APSA reports DSC 80.37 ± 15.53% and ASSD 2.85 ± 1.79 nominal mm
  (Tables 1–2). The ASSD protocol uses a 1 mm grid and a 10 mm cap.
- **Prostate** — The full model with the rank-64 adapter achieved DSC
  80.37 ± 4.13% and HD95 8.35 ± 1.30 mm with native post-processing and equal
  weighting of the five sites. These scores apply only to the full model.
  Table 3 uses native voxel spacing. Table 5 reports voxel-grid distances.
- **Fundus** — Average optic disc (OD) and cup (OC) DSC per image, then images
  within each source run, then the five source means equally. APSA reports
  OD 81.95% and OC 67.00%. VPTTA uses the same checkpoints and short streams.

## Setup

Obtain datasets and checkpoints separately under their respective terms.
Keep source images, patient-specific maps, reference masks and per-case outputs
outside the checkout. Set `OUTPUT_ROOT` to a private directory and use a fresh
output directory when changing protocols.

```bash
git clone https://github.com/lixiangcog/APSA.git
cd APSA
conda create -n apsa python=3.7.9 -y
conda activate apsa
```

Install compatible builds of PyTorch 1.13.1 and TorchVision 0.14.1 for your
CUDA runtime, then install the shared dependencies.

```bash
python -m pip install -r requirements.txt
```

Run the commands below from the repository root. Replace the example paths
with local paths. Each launcher imports code from its own upstream checkout.
Set `PYTHON` to the interpreter for that checkout if using separate environments.

## Cardiac MRI

Use [M&Ms](https://www.ub.edu/mnms/) with the 2D U-Net trained on domain A.
The loader expects single-channel 320 × 320 slices scaled approximately to [−1, 1].
Set up the preprocessed data and the `conf`, `robustbench` and `utils.evaluate`
modules in an [A3-TTA](https://github.com/HiLab-git/A3-TTA) checkout.

```bash
BASE_ROOT=/path/to/A3-TTA \
CHECKPOINT=/path/to/source-A.pth \
OUTPUT_ROOT=/path/to/outputs/cardiac \
bash configs/run_cardiac.sh --run 0 BCD paper
```

The arguments are GPU, domain order and RPR policy. The default `paper`
policy streams B → C → D without resetting at domain boundaries. Each batch
takes one persistent BN update at 5e-5 and five temporary refinement steps
at 2e-4 on a copy. MRE considers 13 candidates. RPR compares the one-step
prediction with the frozen source as in Section 3.4. The earlier `current`
and `plus` modes use an additional calibrated pre-update comparison.

The runner writes `summary_table.csv` and per-domain CSVs under
`OUTPUT_ROOT/BCD_paper/`. Use the upstream capped GeodisTK evaluator for
Table 2, with 10 mm for one empty mask and zero for two empty masks.

## Prostate MRI

The [public variant](#reproducibility) uses the experiment name
`apsa_no_rank64` by default. Use a fresh output directory to keep its
predictions and metrics separate from full-model runs.

Use an APSA-compatible checkout of [PASS](https://github.com/EndoluminalSurgicalVision-IMR/PASS)
with the RUNMC source model (2D U-Net with a ResNet-34 encoder), site lists and paths configured in
`scripts/tta_configs.py`. The runner uses PASS's
`test_time_training_online.base_tta.BaseAdapter` for model and optimizer setup.
Check that the checkout supports the prompt, data adapter and EMA teacher
used by the runner. Data sources include [NCI-ISBI 2013](https://www.cancerimagingarchive.net/analysis-result/isbi-mr-prostate-2013/),
[I2CVB](https://i2cvb.github.io/) and [PROMISE12](https://promise12.grand-challenge.org/Details/).

### Prepare localization maps offline

Use MRI volumes on the same 384 × 384 slice grid as the segmentation loader.
Place images under `<site>/image/<case>.nii.gz` and keep label files separate.
The local BiomedCLIP directory must contain `open_clip_config.json`,
`open_clip_pytorch_model.bin` and a `biomedbert/` model and tokenizer.

```bash
python apsa/prostate/generate_biomedclip_priors.py \
  --model_path /path/to/BiomedCLIP \
  --data_path /path/to/MRI_prostate \
  --save_path /path/to/clip_priors \
  --device cuda:0
```

The generator uses the middle axial slice and the text prompt `Prostate gland.`
(Supplementary Section 2.2.1). It writes `<site>/<case>_clip.npz` with an FP16
`soft_map` in native YX order and an integer `slice_idx`. Use the same case IDs
as PASS. Regenerate maps from older pipelines if their orientation or fallback
center differs. BiomedCLIP runs only during this offline step.

### Run online adaptation

```bash
BASE_ROOT=/path/to/PASS \
CLIP_PRIOR_ROOT=/path/to/clip_priors \
OUTPUT_ROOT=/path/to/outputs/prostate \
GPU=0 bash configs/run_prostate.sh
```

BMC, I2CVB, UCL, BIDMC and HK contain 30, 19, 13, 12 and 12 target volumes,
respectively. Each site starts from the same source state. Updates persist
between patients within a site. The runner makes three passes over each
volume with batches of 16 slices. Missing or incompatible maps stop the run.

Use the selected `pred_final` masks for evaluation. The launcher saves local
prediction archives containing reference masks as well. Keep these files private.
To use the Table 3 distance protocol, evaluate HD95 separately with each
case’s native voxel spacing. The upstream PASS `HD_final` field alone does
not establish a physical distance in mm.

## Fundus segmentation

Use the `OPTIC` directory of [VPTTA](https://github.com/Chen-Ziyang/VPTTA)
with its benchmark optic-disc crops. The loader resizes the 800 × 800 crops
to 512 × 512. Place each source checkpoint at
`MODEL_ROOT/<source>/last-Res_Unet.pth`.

| Source ID | Dataset or cohort | Target list | Images |
| --- | --- | --- | ---: |
| `RIM_ONE_r3` | [RIM-ONE-r3](https://medimrg.webs.ull.es/) | `RIM_ONE_r3_test.csv` | 60 |
| `REFUGE` | [REFUGE](https://refuge.grand-challenge.org/Details/) | `REFUGE_test.csv` | 80 |
| `ORIGA` | [ORIGA](https://doi.org/10.1109/IEMBS.2010.5626137) | `ORIGA_test.csv` | 150 |
| `REFUGE_Valid` | REFUGE-Eval800 | `REFUGE_Valid.csv` | 800 |
| `Drishti_GS` | [Drishti-GS1](https://cvit.iiit.ac.in/projects/mip/drishti-gs/mip-dataset2/Home.php) | `Drishti_GS_test.csv` | 51 |

```bash
BASE_ROOT=/path/to/VPTTA/OPTIC \
DATASET_ROOT=/path/to/Fundus \
MODEL_ROOT=/path/to/source/checkpoints \
OUTPUT_ROOT=/path/to/outputs/fundus \
GPU=0 bash configs/run_fundus.sh
```

Each source runs once. The other four domains follow the order above without
resets. The backbone stays frozen. Adam updates the Fourier prompt once per
image at 0.05 using AdaBN and prior-weighted cup containment (Eq. 6). An
energy increase greater than 0.02 triggers restoration. The final mask uses
a 0.45 disc threshold and an adaptive cup threshold inside the disc.
