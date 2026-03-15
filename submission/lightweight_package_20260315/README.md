# DINOv3 + PSPNet on PASCAL VOC 2012

本项目基于 `MMSegmentation`、本地 `DINOv3` 代码和 `PASCAL VOC 2012 / VOC12Aug` 数据集，实现并验证了一条 `DINOv3 + PSPNet` 语义分割路线，并与官方 `PSPNet + ResNet-50` baseline 做对照。

## 项目任务

题目要求：

- 使用 DINOv3：[https://github.com/facebookresearch/dinov3](https://github.com/facebookresearch/dinov3)，且使用最小模型
- 使用 PSPNet：[https://arxiv.org/pdf/1612.01105](https://arxiv.org/pdf/1612.01105)
- 在 PASCAL VOC 数据集上完成语义分割验证：[https://docs.ultralytics.com/datasets/detect/voc](https://docs.ultralytics.com/datasets/detect/voc)

本项目当前采用的具体方案：

- DINOv3 backbone：`dinov3_vits16`
- segmentation head：`PSPHead`
- auxiliary head：`FCNHead`
- dataset：`VOC2012 + VOC12Aug`

## 截至 2026-03-15 的状态

- [X] 完成 `VOC2012 + VOC12Aug` 数据接入
- [X] 完成 `DINOv3` backbone 到 `MMSegmentation` 的封装与接入
- [X] 完成官方 `PSPNet` baseline 对照评估
- [X] 完成 `DINOv3 + PSPNet` 20k 训练与测试
- [X] 完成 `DINOv3 + PSPNet` 从 20k 续训到 40k 的实验
- [X] 完成训练、评估、续训脚本与结果记录流程
- [ ] 继续做性能优化与结构改进

## 结果概览

| Method                   | Backbone      |                  Train iters | Dataset  |  mIoU |  aAcc | Notes                               |
| ------------------------ | ------------- | ---------------------------: | -------- | ----: | ----: | ----------------------------------- |
| Official PSPNet baseline | ResNet-50-D8  | official VOC12Aug checkpoint | VOC12Aug | 76.78 | 94.79 | 官方对照                            |
| DINOv3 + PSPNet          | dinov3_vits16 |                        20000 | VOC12Aug | 76.59 | 94.29 | 第一版稳定收敛结果                  |
| DINOv3 + PSPNet          | dinov3_vits16 |                        40000 | VOC12Aug | 76.81 | 94.29 | 从 20k 续训到 40k 的最终 checkpoint |

## 当前结论

- 从“题目要求是否完成”的角度看，项目主目标已经完成：`DINOv3 + PSPNet` 已实现，并且已经在 `PASCAL VOC` 上完成有效验证。
- 从“性能是否明显超过官方 PSPNet baseline”的角度看，目前还没有形成明显优势。
- `40k` 相比 `20k` 只有小幅提升：`76.59 -> 76.81`，相比官方 baseline `76.78` 仅高 `0.03`。
- `40k` 阶段最好的验证点不是最终 checkpoint。验证集最佳点出现在 `iter_36000` 左右，`mIoU = 77.92`；最终 `iter_40000` 回落到 `76.81`。
- 这说明当前 DINO 路线已经可以学到更好的点，但后半程波动较大，优先级更高的工作应该是“保存并挑选 best checkpoint”，而不是单纯继续拉长训练步数。
- 当前较弱的类别主要集中在小目标和细结构类别，例如 `bicycle`、`boat`、`chair`、`diningtable` 等，后续优化应更多关注空间细节能力、多层特征利用和训练稳定性。

## 项目进度评估

“用 DINOv3 最小模型 + PSPNet 实现语义分割并在 VOC 上验证”这一目标已经完成。

“具备可复现实验工程”这一目标也已经完成。

如果按研究优化目标来评估：

- 当前处于“主线打通、结果拿到、进入性能优化阶段”。
- 项目整体进度可以认为约为 `85%~90%`。

更具体地说：

- 工程完成度：高
- 结果可信度：高
- 性能领先性：一般
- 后续优化空间：明确存在

## 本项目的语义分割算法说明

这一节不再抽象介绍 PSPNet，而是直接按照本项目当前代码实现来说明整条语义分割算法。

### 1. 整体流程

本项目的前向过程可以概括为：

```text
输入图像
  -> SegDataPreProcessor 归一化、padding、整理 batch
  -> DINOv3ViTBackbone 提取中间层特征
  -> 主分支：PSPHead 做金字塔池化并输出主 logits
  -> 辅助分支：FCNHead 输出辅助 logits
  -> 上采样到标签分辨率
  -> 计算分割损失并训练
```

在本项目里，真正负责“编码图像语义”的部分是 `DINOv3`，真正负责“把特征变成分割结果”的部分是 `PSPHead + FCNHead`。

### 2. DINOv3 是如何作为 backbone 接入的

本项目没有直接修改 `mmsegmentation` 源码，而是通过自定义 backbone 封装把 DINOv3 挂到 `mmseg` 的注册表中。

实现位置：

- `src/pspnet_dinov3/models/backbones/dinov3_vit_backbone.py`
- `src/pspnet_dinov3/models/__init__.py`

接入方式如下：

1. 配置文件里通过 `custom_imports` 导入 `src.pspnet_dinov3.models`
2. `DINOv3ViTBackbone` 通过 `@MODELS.register_module()` 注册为一个可被 `mmseg` 识别的 backbone
3. 在配置中把 `model.backbone.type` 设为 `DINOv3ViTBackbone`
4. 训练和评估时由 `Runner.from_cfg(cfg)` 自动构建 `EncoderDecoder`

也就是说，从框架视角看，你的 DINO 版模型仍然是一个标准的 `EncoderDecoder` 分割模型，只不过 backbone 不再是 `ResNetV1c`，而是你自己封装的 `DINOv3ViTBackbone`。

### 3. DINOv3 预训练权重是如何加载的

当前 DINO 配置中：

- `model_name = 'dinov3_vits16'`
- `weights_path = artifacts/checkpoints/dinov3_vits16_pretrain_lvd1689m-08c60483.pth`

训练脚本会先把这个路径解析成项目内绝对路径，然后在 backbone 初始化时调用本地 DINOv3 工厂函数加载预训练权重。

这一步的意义是：

- DINOv3 提供预训练视觉表征
- PSPNet 部分不负责学习底层视觉表示，而是建立在 DINOv3 特征之上完成分割

同时，本项目还专门重写了 backbone 的 `init_weights()`，避免 `mmengine` 在构建模型时把已经加载好的 DINOv3 权重又重新初始化掉。

### 4. DINOv3 的特征是怎么传给 PSPNet 的

这里更准确地说，传给 `PSPHead` 的不是“模型参数”，而是 **backbone 计算出来的中间特征张量**。

本项目当前配置为：

- `out_indices = (5, 8, 11)`
- `decode_head.in_index = 2`
- `auxiliary_head.in_index = 1`

含义如下：

- `DINOv3ViTBackbone` 会从第 `5`、`8`、`11` 个 transformer block 取出三个特征图
- 在 forward 里调用 `get_intermediate_layers(..., reshape=True, norm=True)`，把 token 特征恢复成 `B x C x H x W` 形式
- 返回的特征元组可以记作 `(F5, F8, F11)`
- `PSPHead` 读取 `F11`
- `FCNHead` 读取 `F8`

因此，本项目的主干到分割头的数据流是：

```text
image
  -> DINOv3 block 5, 8, 11
  -> (F5, F8, F11)
  -> PSPHead(F11)
  -> FCNHead(F8)
```

以当前 `crop_size = 512 x 512`、`patch_size = 16` 为例，DINOv3 输出特征图的空间分辨率大致是 `32 x 32`，通道数为 `384`。`PSPHead` 对最深层特征做 `pool_scales=(1, 2, 3, 6)` 的金字塔池化，再通过卷积和分类层生成 `21` 类分割 logits；辅助头则对中间层特征做一个轻量级 `FCNHead` 监督。

训练时损失可以写成：

```text
L = L_decode + 0.4 * L_aux
```

其中：

- 主损失来自 `PSPHead`
- 辅助损失来自 `FCNHead`
- 推理时只使用主分支输出，辅助头只在训练中起稳定优化作用

### 5. 它和原始 PSPNet 网络有什么不同

从框架结构看，当前模型仍然是 “backbone + PSPHead + auxiliary head” 的 PSPNet 风格分割器；真正的变化主要发生在 backbone 和训练策略上。

| 对比项          | 原始 PSPNet baseline        | 本项目 DINOv3 + PSPNet             |
| --------------- | --------------------------- | ---------------------------------- |
| backbone        | `ResNetV1c-50`              | `DINOv3ViTBackbone(dinov3_vits16)` |
| backbone 预训练 | `open-mmlab://resnet50_v1c` | 本地 DINOv3 预训练权重             |
| 特征来源        | CNN stage 特征              | Transformer block 中间层特征       |
| 主头输入        | stage4，`2048` 通道         | block11，`384` 通道                |
| 辅助头输入      | stage3，`1024` 通道         | block8，`384` 通道                 |
| 主头通道数      | `512`                       | `256`                              |
| 辅助头通道数    | `256`                       | `128`                              |
| 优化器          | `SGD`                       | `AdamW`                            |
| backbone 学习率 | 与整体一致                  | 使用 `lr_mult=0.1` 做小学习率微调  |
| 特征建模方式    | 卷积层级金字塔 + 空洞卷积   | patch token + Transformer 表征     |

再具体一点：

- 原始 PSPNet baseline 依赖 `ResNet` 的分层卷积特征，主头读取最深层 CNN 特征，辅助头读取次深层 CNN 特征
- 本项目的 DINO 版不再依赖 ResNet stage，而是从 ViT 的中间 block 中抽取特征
- 原始 baseline 使用的是典型语义分割 `SGD + PolyLR` 风格
- DINO 版为了适配预训练 Transformer，改成了 `AdamW`，并让 backbone 使用更小学习率

所以，本项目本质上不是“重新设计了 PSPNet”，而是 **保留了 PSPNet 的分割头结构，把 backbone 从 ResNet 换成了 DINOv3，并针对 Transformer 做了相应的特征对接与优化策略调整**。

### 6. 当前效果上有什么改进

从工程和实验角度看，当前实现已经带来了几类明确改进：

#### 工程层面的改进

- DINOv3 已经能够稳定接入 `mmsegmentation`
- DINO 路线已经正常训练，不再出现早期的“全背景坍缩”
- 已支持从 `iter_20000.pth` 恢复并继续训练到 `40000`
- 已形成 baseline / DINO / eval / resume 的完整实验闭环

#### 数值结果上的变化

- DINO 20k：`mIoU = 76.59`
- DINO 40k：`mIoU = 76.81`
- 官方 PSPNet baseline：`mIoU = 76.78`

这说明：

- `40k` 相比 `20k` 有小幅提升，说明继续训练是有效的
- DINO 版最终已经基本追平官方 PSPNet baseline
- 但到目前为止，还没有形成“显著超过 baseline”的结果

#### 更细一点的观察

- `40k` 阶段验证集最好点出现在 `iter_36000` 左右，`mIoU = 77.92`
- 最终 `iter_40000` 回落到 `76.81`

因此，当前最重要的结论不是“DINO 已经明显更强”，而是：

- DINOv3 作为 backbone 的方案已经被验证为可行
- 这条路线具备继续优化的潜力
- 当前的瓶颈已经不是“模型接不起来”，而是“如何把 DINO 的潜力稳定释放出来”

## 当前实现

### DINOv3 + PSPNet

- config：`configs/dinov3_pspnet_vits16_voc12.py`
- backbone：`dinov3_vits16`
- `backbone.out_indices = (5, 8, 11)`
- `decode_head = PSPHead`, `in_index = 2`
- `auxiliary_head = FCNHead`, `in_index = 1`
- optimizer：`AdamW`
- backbone lr：`1e-5`
- head lr：`1e-4`

### PSPNet baseline

- config：`configs/pspnet_r50_voc12_baseline.py`
- model：`PSPNet + ResNet-50-D8`
- 与官方 `pspnet_r50-d8_4xb4-20k_voc12aug-512x512` 配置风格对齐

## 数据集

当前项目使用本地 `VOC2012 + VOC12Aug`：

```text
data/VOCdevkit/VOC2012/
├─ JPEGImages/
├─ SegmentationClass/
├─ SegmentationClassAug/
└─ ImageSets/Segmentation/
   ├─ train.txt
   ├─ aug.txt
   ├─ trainaug.txt
   └─ val.txt
```

说明：

- `train.txt` 是原始 VOC2012 训练集
- `aug.txt` 和 `SegmentationClassAug/` 对应 VOC12Aug 增强标注
- 验证集使用 `val.txt`

## 常用命令

### 1. 训练 DINOv3 + PSPNet

```powershell
python .\scripts\train_dinov3_pspnet.py
```

### 2. 评估 DINOv3 checkpoint

```powershell
python .\scripts\eval_dinov3_pspnet.py `
  --checkpoint .\artifacts\work_dirs\dinov3_pspnet_vits16_voc12\iter_20000.pth
```

### 3. 从 20k 继续训练到 40k

```powershell
python .\scripts\train_dinov3_pspnet.py --resume --max-iters 40000
```

说明：

- 这里的 `40000` 是总训练步数，不是“再加 40000 步”
- `--resume` 会自动从 `work_dir/last_checkpoint` 恢复

### 4. 评估 40k 阶段的候选 checkpoint

```powershell
python .\scripts\eval_dinov3_pspnet.py `
  --checkpoint .\artifacts\work_dirs\dinov3_pspnet_vits16_voc12\iter_36000.pth
```

### 5. 训练 baseline

```powershell
python .\scripts\train_pspnet_baseline.py
```

### 6. 评估官方 baseline

```powershell
python .\scripts\eval_official_pspnet_baseline.py
```

## 关键日志

- 官方 baseline 评估日志：`artifacts/eval/pspnet_r50_voc12_baseline_official/20260314_123358/20260314_123358.log`
- DINO 20k 训练日志：`artifacts/work_dirs/dinov3_pspnet_vits16_voc12/20260314_123849/20260314_123849.log`
- DINO 40k 续训日志：`artifacts/work_dirs/dinov3_pspnet_vits16_voc12/20260314_230024/20260314_230024.log`

## 最值得继续做的下一步

1. 为训练过程增加按 `mIoU` 保存 best checkpoint 的能力
2. 单独评估 `iter_30000`、`iter_34000`、`iter_36000` 等候选模型，而不是只看 `iter_40000`
3. 尝试更高输入分辨率，例如 `640x640`
4. 尝试更适合 ViT 的多层特征融合方式，而不是只依赖单层 `PSPHead`
5. 尝试更稳的优化策略，例如更小的 resume 学习率或 layer-wise lr decay

## 关键文件

```text
configs/dinov3_pspnet_vits16_voc12.py
configs/pspnet_r50_voc12_baseline.py
scripts/train_dinov3_pspnet.py
scripts/eval_dinov3_pspnet.py
scripts/train_pspnet_baseline.py
scripts/eval_pspnet_baseline.py
scripts/eval_official_pspnet_baseline.py
src/pspnet_dinov3/models/backbones/dinov3_vit_backbone.py
src/pspnet_dinov3/voc.py
```

## 备注

- `artifacts/work_dirs/.../*.py` 是每次运行时冻结下来的配置快照
- 更推荐以 `configs/` 目录下的原始配置文件为准
- 所有测试结果都会追加写入 `artifacts/results/*.jsonl`
