# XLsimulation

## 训练和谱峰预测

两套模型分别使用自己的 `spectrum_transformer` 包。请在对应的 `transfomer` 目录下启动独立的 Python 进程。依赖见 [requirements_XLsimulation.txt](requirements_XLsimulation.txt)。训练数据、整肽标签和模型权重需在本地提供。

### NMS2

在 [model_xl/transfomer](model_xl/transfomer) 下运行。训练入口按数据格式选择通道数。v1、v2 使用六通道，v3 追加 B4+ 和 Y4+。下例使用 v3 数据，按验证集 cosine 选择权重。

```sh
python -m spectrum_transformer.cli.train_xl --device cuda --dataset-dir /path/to/nms2_4plus --batch-size 8 --epochs 20 --seed 42 --lr 0.0003 --weight-decay 0.0003 --peak-presence --presence-loss-weight 0.45 --peak-ranking-weight 0.1 --selection-metric cosine
```

双链平衡消融 V1 在上方命令末尾加 `--chain-cosine-weight 0.5`。该参数取值为 0–1，默认 0 沿用联合谱损失。设为 0.5 时，联合谱和按肽对计算的单链平均各占余弦项的一半，余弦总权重仍为 0.20。无目标信号的链不参与单链平均，双链均空时沿用联合项。保留 `--selection-metric cosine` 可继续按验证集联合余弦选模。

`training_history.csv` 中的 `train_joint_cosine_loss`、`train_chain_cosine_loss` 和 `train_balanced_cosine_loss` 分别记录联合、单链平均和实际混合损失。验证和测试新增 `mean_chain_cosine`、`min_chain_cosine` 及 `lower_energy_chain_cosine`。低能量链按目标格点强度平方和判定，剔除空链和同能量肽对。其 5% 精确率和召回率按格点计算，未合峰。用 `python -m unittest -v test_xl_chain_cosine` 可在 CPU 上检查损失和梯度。

[NMS2PeakPredictor](model_xl/transfomer/nms2_inference.py) 使用 CUDA 和 CuPy，接受 v2 或 v3 权重。输入为按训练顺序排列的双肽 ASCII 编码、甲硫氨酸氧化掩码、链长和从 1 开始的交联位点。每个有效候选返回全部正强度峰的 m/z 和预测强度。

```python
import numpy as np
from nms2_inference import NMS2PeakPredictor

model = NMS2PeakPredictor("/path/to/nms2/best.pt", "cuda:0")
aa = np.array([[list(b"ACKMGW"), list(b"FWAKYV")]], dtype=np.uint8)
spectrum = dict(precursor_charge=4, precursor_mz=702.6, retention_time_seconds=1542.)
peaks = model.peaks(aa, aa == ord("M"), [[6, 6]], [[3, 4]], spectrum)
```

### CMS2

在 [model_xl_cms2/transfomer](model_xl_cms2/transfomer) 下运行。训练支持 v4 十二通道和 v5 十八通道。下例使用 v4 数据和与各划分对齐的五偏移整肽标签。

```sh
python -m spectrum_transformer.cli.train_xl --device cuda --dataset-dir /path/to/cms2 --intact-labels-dir /path/to/intact_5offset --batch-size 16 --epochs 20 --seed 42 --lr 0.0005 --weight-decay 0.0003 --selection-metric cosine
```

[CMS2PeakPredictor](model_xl_cms2/transfomer/cms2_inference.py) 使用 v4 五偏移权重。CUDA 默认 FP16，CPU 默认 FP32。可在构造时传入 `precision="fp32"`。理论 m/z 保持 FP64，筛峰前将强度转为 FP32。默认保留强度严格大于 `max(0.01, 0.05 * 最大强度)` 的峰，传入 `cutoff=None` 可返回所有正强度峰。

```python
from cms2_inference import CMS2PeakPredictor

model = CMS2PeakPredictor("/path/to/cms2/best.pt", "cuda:0")
row = dict(sequence_a="AKTGSLR", sequence_b="VEAKFLK", modifications_a=[], modifications_b=[])
spectrum = dict(precursor_charge=4, isolation_center_mz=702.6, retention_time_seconds=1542.)
peaks = model.peaks([(row, 2, 4)], spectrum, "DSSO")
```

每条候选使用 `(row, site_a, site_b)`，位点从 1 开始。支持 DSSO 和 DSBU。修饰列表中的每项包含 `position_1based`、`name` 和 `delta_ticks`（质量增量乘以 10⁸）。C 需标注 Carbamidomethyl，M 可标注 Oxidation。输出按输入顺序排列，无效候选返回 `None`。

两套训练命令都可添加 `--smoke`，用一个真实批次检查前向、反向、优化器更新和权重重载。
