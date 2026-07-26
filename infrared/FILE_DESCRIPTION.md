# Infrared-Guided DiffusionTrack Required Files

本目录整理红外模态条件扩散跟踪需要上传的核心代码。路径保持与原项目一致。

## 1. 实现总体说明

红外实验复用了前面深度条件分支的代码接口。代码中变量名仍然使用 `depth`，但在 RGB-T/VT-Person-MOT 实验中，它实际表示红外图像 TIR。

红外条件引入方式为第一路特征级条件注入：

```text
TIR image -> MultiScaleDepthConditionAdapter -> R3/R4/R5
F'_l = Proj(F_l) + R_l
```

即红外图经过多尺度 adapter 生成条件残差，并逐尺度加到 RGB FPN 投影特征上。

## 2. 核心模型改动

### `diffusion/models/depth_condition.py`

提供红外条件分支实际使用的多尺度 adapter。虽然文件名和类名中包含 `depth`，但红外实验中输入为 TIR 图像。

关键模块：

- `MultiScaleDepthConditionAdapter`
- `ZeroConv2d`

### `diffusion/models/diffusionnet.py`

负责在 RGB FPN 特征投影后加入红外条件残差：

```python
l_feat = l_feat + depth_residuals[level_idx]
```

在红外实验语义下，该语句就是：

```text
RGB projected feature + TIR residual
```

### `diffusion/models/diffusion_models.py`

保留扩散动态头、RoIAlign、分类头、回归头和关联得分头逻辑。红外特征融合发生在该模块之前，但该模块会在融合特征上进行 RoIAlign 和多步去噪。

### `diffusion/models/diffusion_head.py`

保留扩散 proposal 初始化和去噪采样逻辑。红外实验主要使用原始 proposal 去噪流程，不依赖深度 proposal 初始化策略。

## 3. VT-Person-MOT 红外配置

### `exps/example/mot/rgbt_guided/yolox_x_diffusion_track_vtmot_person_base.py`

VT-Person-MOT 的基础配置，定义：

- `vtmot_root`
- `tir_root`
- train/val annotation
- input size
- proposal number
- MOT metric evaluation
- best IDF1/MOTA checkpoint saving

同时在数据加载中传入：

```python
depth_root=self.tir_root
return_depth=getattr(self, "use_depth", False)
```

### `exps/example/mot/rgbt_guided/yolox_x_diffusion_track_vtmot_person_baseline.py`

RGB-only baseline 配置：

```python
self.use_depth = False
self.use_depth_assoc_bias = False
```

### `exps/example/mot/rgbt_guided/yolox_x_diffusion_track_vtmot_person_tir.py`

红外条件 adapter-only 训练配置：

```python
self.use_depth = True
self.depth_adapter_type = "multiscale"
```

训练时冻结原模型，仅训练 TIR adapter：

```python
for param in self.model.parameters():
    param.requires_grad = False
for param in self.model.depth_adapter.parameters():
    param.requires_grad = True
```

### `exps/example/mot/rgbt_guided/yolox_x_diffusion_track_vtmot_person_tir_head.py`

红外条件推理/训练配置变体，启用 TIR adapter，并保留原跟踪头设置。

## 4. VT-MOT 数据准备

### `tools/prepare_vtmot_single_class.py`

用于从 VT-MOT 中构建单类别 VT-Person-MOT 数据集。主要功能：

- 读取 visible 图像作为 RGB 输入。
- 读取 infrared 图像作为 TIR 条件图。
- 根据 gt 文件筛选指定类别，例如 pedestrian。
- 生成 MOT 风格目录。
- 生成 COCO 格式 train.json 和 val.json。
- 将红外图整理到 `datasets_tir/vt_person_mot`。

红外图被保存为 `.png`，以兼容 `MOTDataset.load_depth()`。

## 5. 训练与推理入口

### `tools/train.py`

训练入口。配合 VT-Person-MOT 配置可训练：

- RGB-only baseline
- TIR adapter-only 模型

### `tools/track.py`

推理入口。支持：

- `--depth-ablation none/zero/one/random/shuffle`
- `--num-boxes`
- `--same-thresh`
- `--skip-det-eval`

红外消融实验中的 zero/random/shuffle 实际是对 TIR 条件图做替换。

## 6. 红外评估与可视化脚本

### `tools/eval_trackeval_vt_person.py`

将 VT-Person-MOT 结果转换为 TrackEval 可评估格式，并调用 TrackEval 统一评估。

### `tools/eval_vt_person_tir_unified_num500.sh`

统一运行红外实验主要推理组，包括 baseline、TIR 条件、条件消融、辅助关联和初始化等。

### `tools/eval_vt_person_tir_ablation_num500.sh`

红外条件消融推理脚本，例如 TIR real/zero/one/random/shuffle。

### `tools/eval_vt_person_tir_association.sh`

红外辅助关联实验脚本。

### `tools/eval_vt_person_tir_foreground_init.sh`

红外引导 proposal 初始化实验脚本。

### `tools/visualize_vt_person_tir_gt_images.py`

用于可视化 VT-Person-MOT 中 RGB/TIR 图像和标注。

## 7. YOLOX 数据和评估改动

### `yolox/data/datasets/mot.py`

支持从 `depth_root` 读取红外条件图。

### `yolox/data/data_prefetcher.py`

支持训练 batch 中包含红外条件图。

### `yolox/data/datasets/mosaicdetection.py`

支持数据增强流程中同步处理条件图。

### `yolox/data/data_augment.py`

支持 transform 中同步处理 RGB 与红外条件图。

### `yolox/core/trainer.py`

支持训练时 MOT 指标评估和 best IDF1/MOTA 权重保存。

### `yolox/evaluators/diffusion_mot_evaluator_kl.py`

支持推理时将红外条件图传入模型，并保存 MOT 跟踪结果。

### `yolox/evaluators/mot_metrics.py`

训练期间解析 MOT 指标并记录最佳结果。

### `yolox/tracker/diffusion_tracker_kl.py`

保留在线跟踪关联逻辑，以及红外/深度条件推理参数共用的接口。

## 8. 重要命名说明

由于红外实验复用了深度条件代码，代码变量名和论文表述需要区分：

```text
代码中的 depth_root     -> 红外实验中表示 tir_root
代码中的 depth          -> 红外实验中表示 TIR 图像
代码中的 depth_adapter  -> 红外实验中表示 TIR Adapter
代码中的 depth_residual -> 红外实验中表示 TIR residual
```

论文和报告中建议统一写作：

- 红外条件图
- TIR Adapter
- 红外条件残差
- RGB-T 条件特征

