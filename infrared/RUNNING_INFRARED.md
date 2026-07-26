# Running Infrared-Guided Code

本目录是红外模态条件扩散跟踪的精简可运行源码。它不包含 VT-Person-MOT 数据、红外图缓存和权重文件。

## 运行前需要准备

在本目录下准备：

```text
datasets/vt_person_mot
datasets_tir/vt_person_mot
diffisiontrack_mot17_ckpt.pth.tar 或其他 checkpoint
```

如果要使用 TrackEval 统一评估，还需要：

```text
TrackEval/
```

## 数据准备命令示例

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

## 推荐推理命令

红外条件模型：

```bash
python tools/track.py \
  -f exps/example/mot/rgbt_guided/yolox_x_diffusion_track_vtmot_person_tir.py \
  -c <checkpoint.pth.tar> \
  -expn vt_person_tir_eval \
  -b 1 \
  -d 1 \
  --no-fuse \
  --num-boxes 500 \
  --same-thresh 0.9 \
  --skip-det-eval
```

RGB-only baseline：

```bash
python tools/track.py \
  -f exps/example/mot/rgbt_guided/yolox_x_diffusion_track_vtmot_person_baseline.py \
  -c <checkpoint.pth.tar> \
  -expn vt_person_baseline_eval \
  -b 1 \
  -d 1 \
  --no-fuse \
  --num-boxes 500 \
  --same-thresh 0.9 \
  --skip-det-eval
```

## 推荐训练命令

```bash
python tools/train.py \
  -f exps/example/mot/rgbt_guided/yolox_x_diffusion_track_vtmot_person_tir.py \
  -c diffisiontrack_mot17_ckpt.pth.tar \
  -expn vt_person_mot_tir_num500 \
  -b 1 \
  -d 1
```

## 说明

红外实验复用了深度条件接口，因此代码中的 `depth` 在本目录语义上表示 TIR 红外图。红外图默认从 `datasets_tir/vt_person_mot` 读取，RGB 数据默认从 `datasets/vt_person_mot` 读取。

