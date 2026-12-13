# APSA

**State-Aware Continual Test-Time Adaptation via Anatomical Prior Guidance for Medical Image Segmentation**

Anatomical Prior-guided Selection and Adaptation (APSA) selects a segmentation
for each scan or image and decides which model updates to carry forward.
It can keep a refined mask while reverting the update that produced it.

[Reproducibility](#reproducibility) · [Results](#results) · [Setup](#setup) · [Cardiac MRI](#cardiac-mri) · [Prostate MRI](#prostate-mri) · [Fundus segmentation](#fundus-segmentation)

![Comparison of source-only inference, model and prompt adaptation, and APSA](assets/apsa_overview.png)

*Each task runs independently. A and S are qualitative indicators of anatomical
awareness and model update safeguards, respectively.*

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

APSA uses fixed settings and no target labels for adaptation, mask selection
and state retention. The evaluator scores predictions against reference masks.

## Reproducibility

The repository includes the APSA implementations, configurations and launch
scripts. To run the benchmarks in Tables 1–4, supply the resources below and
reference masks for scoring. Each baseline requires its own implementation.

| Task | Entry point | External resources and evaluation |
| --- | --- | --- |
| Cardiac MRI (Tables 1–2) | [Cardiac runner](configs/run_cardiac.sh) | A3-TTA, preprocessed M&Ms slices and the domain A checkpoint. Evaluate ASSD on the nominal 1 mm grid. |
| Prostate MRI (Table 3) | [Prostate runner](configs/run_prostate.sh) | APSA-compatible PASS, the RUNMC checkpoint and five target sites. Use the [map generator](apsa/prostate/generate_biomedclip_priors.py) with BiomedCLIP and set `CLIP_PRIOR_ROOT`. Compute HD95 using each scan’s native voxel spacing. |
| Fundus (Table 4) | [Fundus runner](configs/run_fundus.sh) | VPTTA’s OPTIC environment, optic-disc crops, ordered target lists and five source checkpoints. |

The prostate runner updates normalization parameters, feature prompts and the
data adapter. It omits the rank-64 adapter and separate optimizer group used
in the Table 3 experiments.

Component tests used synthetic prostate maps and synthetic fundus inputs
with a mock fundus model.

## Results

The paper reports mean Dice similarity coefficients (DSC, %).
Gains are percentage points over source-only inference.

| Task | Source only | Comparator | APSA | Gain | Reference |
| --- | ---: | ---: | ---: | ---: | --- |
| Cardiac M&Ms | 69.72 | A3-TTA 79.23 | **80.37** | +10.65 | Table 1 |
| Multi-site prostate MRI (full model) | 72.36 | PASS 77.14 | **80.37** | +8.01 | Table 3 |
| Fundus optic disc and cup | 66.06 | VPTTA 71.93 | **74.48** | +8.42 | Table 4 |

- **Cardiac** — Average LV, MYO and RV within each slice, then pool all 4,091
  slices. APSA reports DSC 80.37 ± 15.53% and ASSD 2.85 ± 1.79 nominal mm
  (Tables 1–2). The ASSD protocol uses a 1 mm grid and a 10 mm cap.
- **Prostate** — With native post-processing and equal weighting across the
  five sites, the full model achieved DSC 80.37 ± 4.13% and HD95 8.35 ± 1.30 mm.
  Table 3 uses native voxel spacing. Table 5 reports voxel-grid distances.
- **Fundus** — Average optic disc (OD) and cup (OC) DSC per image, then images
  within each source run, then the five source means equally. APSA reports
  OD 81.95% and OC 67.00%. VPTTA uses the same checkpoints and short streams.

## Setup

Store patient data, localization maps and reference masks outside the checkout.
Set `OUTPUT_ROOT` to a separate private directory for each experiment.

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
prediction with the frozen source. The `current` and `plus` modes add a
calibrated pre-update comparison.

The runner writes `summary_table.csv` and per-domain CSVs under
`OUTPUT_ROOT/BCD_paper/`. Use the upstream capped GeodisTK evaluator for
Table 2, with 10 mm for one empty mask and zero for two empty masks.

## Prostate MRI

Use an APSA-compatible checkout of [PASS](https://github.com/EndoluminalSurgicalVision-IMR/PASS)
with the RUNMC source model (2D U-Net with a ResNet-34 encoder), site lists and paths configured in
`scripts/tta_configs.py`. The runner uses PASS's
`test_time_training_online.base_tta.BaseAdapter` for model and optimizer setup.
The checkout must support feature prompts, the data adapter and the EMA teacher.
Data sources include [NCI-ISBI 2013](https://www.cancerimagingarchive.net/analysis-result/isbi-mr-prostate-2013/),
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

BiomedCLIP runs offline on the middle axial slice with the prompt `Prostate gland.`
The generator writes `<site>/<case>_clip.npz` with an FP16 `soft_map` in native
YX order and an integer `slice_idx`. Use the same case IDs as PASS. Regenerate
older maps if their orientation or fallback center differs.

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

The default `EXP_NAME` is `apsa_no_rank64`. Prediction archives under
`OUTPUT_ROOT` contain the selected mask (`pred_final`) and reference mask
(`target`). For HD95 in millimetres, compute distances separately from these
two masks using each scan’s native voxel spacing.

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
image at 0.05 using AdaBN and prior-weighted cup containment. An energy
increase greater than 0.02 restores the previous prompt. The final mask uses
a 0.45 disc threshold and an adaptive cup threshold inside the disc.
