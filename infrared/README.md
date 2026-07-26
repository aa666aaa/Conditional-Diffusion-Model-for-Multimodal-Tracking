# Infrared-Guided DiffusionTrack

This package contains the minimal code needed to run infrared-conditioned DiffusionTrack on VT-Person-MOT. Datasets and checkpoints are not included.

## Environment

Install the project in the DiffusionTrack environment:

```bash
pip install -r requirements.txt
pip install -v -e .
```

## Data

Prepare RGB images and infrared images in aligned MOT-style folders:

```text
datasets/vt_person_mot/
├── annotations/
│   ├── train.json
│   └── val.json
├── train/
└── val/

datasets_tir/vt_person_mot/
├── train/
└── val/
```

If the data is stored elsewhere, create symbolic links:

```bash
mkdir -p datasets datasets_tir
ln -s /path/to/vt_person_mot datasets/vt_person_mot
ln -s /path/to/vt_person_mot_tir datasets_tir/vt_person_mot
```

If VT-Person-MOT has not been prepared from VT-MOT:

```bash
python tools/prepare_vtmot_single_class.py \
  --src-root /path/to/VTMOT_test/images/test \
  --out-root datasets/vt_person_mot \
  --tir-root datasets_tir/vt_person_mot \
  --gt-file gt.txt \
  --keep-classes 1 \
  --category-name pedestrian \
  --val-count 8 \
  --seed 8823
```

## Train

Train the infrared-conditioned model with 500 proposal boxes:

```bash
python tools/train.py \
  -f exps/example/mot/rgbt_guided/yolox_x_diffusion_track_vtmot_person_tir.py \
  -c diffisiontrack_mot17_ckpt.pth.tar \
  -expn vt_person_mot_tir_num500 \
  -b 1 \
  -d 1
```

Training checkpoints are saved in:

```text
DiffusionTrack_outputs/vt_person_mot_tir_num500/
```

## Test

Run VT-Person-MOT validation tracking:

```bash
python tools/track.py \
  -f exps/example/mot/rgbt_guided/yolox_x_diffusion_track_vtmot_person_tir.py \
  -c DiffusionTrack_outputs/vt_person_mot_tir_num500/best_mota_ckpt.pth.tar \
  -expn vt_person_tir_eval \
  -b 1 \
  -d 1 \
  --no-fuse \
  --num-boxes 500 \
  --same-thresh 0.9 \
  --skip-det-eval
```

Tracking results are saved in:

```text
DiffusionTrack_results/vt_person_tir_eval/track_results/
```

## Notes

- The infrared frames must be aligned with the RGB frames by sequence and frame name.
- The code reuses the existing `depth` condition interface to load infrared images.
- `diffisiontrack_mot17_ckpt.pth.tar` should be placed in the package root or replaced with an absolute checkpoint path.
