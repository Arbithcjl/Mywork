# Photon CNN-LSTM Heatmap Localizer

这是面向“单光子时间计数直方图 → 目标距离”的工程化训练项目。

当前版本已经从直接距离回归改为 **时间 bin 概率预测**：

```text
输入直方图 X
→ 多通道特征：log_hist + time_coord + residual/matched_filter
→ CNN-BiLSTM
→ 每个时间 bin 的目标回波概率
→ argmax / soft-argmax 换算距离
```

## 1. 环境

```bash
conda create -n photon_cnn_lstm python=3.10 -y
conda activate photon_cnn_lstm
pip install -r requirements.txt
```

GPU 版本 PyTorch 请根据自己的 CUDA 版本到 PyTorch 官网选择安装命令。

## 2. 数据放置

把原始数据集放到：

```text
datasets/single_point_dataset.npz
```

需要包含：

```text
X: (N, T) 单光子直方图
y: (N,) 真实距离，单位 m
bin_width_ns: 时间 bin 宽度，可选但建议保留
```

## 3. 划分数据集

```bash
python split_dataset.py --config configs/photon_config.yaml
```

输出：

```text
datasets/splits/train.npz
datasets/splits/val.npz
datasets/splits/test.npz
```

## 4. 训练

```bash
python train.py --config configs/photon_config.yaml
```

训练输出：

```text
outputs/photon_depth_heatmap/best_model.pth
outputs/photon_depth_heatmap/train_log.csv
outputs/photon_depth_heatmap/figures/loss_curve.png
outputs/photon_depth_heatmap/figures/val_error_curve.png
logs/photon_depth_heatmap/
```

## 5. 测试

```bash
python test.py --config configs/photon_config.yaml
```

测试输出：

```text
outputs/photon_depth_heatmap/test_results.csv
outputs/photon_depth_heatmap/figures/pred_vs_true.png
outputs/photon_depth_heatmap/figures/error_histogram.png
outputs/photon_depth_heatmap/figures/sample_hist_*.png
```

`test_results.csv` 中包含：

```text
true_depth_m
pred_depth_argmax_m
pred_depth_soft_m
error_m
abs_error_m
max_probability
```

默认用 `pred_depth_argmax_m` 作为主预测结果，因为目标峰定位任务中 argmax 通常比 soft-argmax 更不容易被多峰概率平均拉偏。

## 6. 重要配置

见 `configs/photon_config.yaml`。

### 输入通道

```yaml
data:
  add_time_channel: true
  auxiliary_channel: "residual"     # none / residual / matched_filter
```

默认三通道：

```text
1. log1p 后的直方图
2. 时间坐标 0~1
3. 背景残差通道
```

如果想改用匹配滤波通道：

```yaml
data:
  auxiliary_channel: "matched_filter"
```

### 固定全局门控

```yaml
data:
  gate_min_ns: 33.5
  gate_max_ns: 360.0
```

这是任务范围约束，不是样本级动态门控，不使用真实距离参与推理。

### 热力图标签

```yaml
data:
  heatmap_sigma_ns: 1.2
```

表示以真实回波时间为中心生成高斯概率标签。

### 损失函数

```yaml
training:
  loss: "heatmap_kl_plus_depth"
  depth_loss_weight: 0.2
  depth_loss_normalized: true
```

总损失：

```text
KLDiv(预测时间概率分布, 真实高斯 heatmap)
+ depth_loss_weight * SmoothL1(soft-argmax 距离, 真实距离)
```

## 7. 修改逻辑

相对于旧版本，本版本主要修改：

1. 由直接距离回归改成时间 bin 概率预测；
2. 输入增加时间坐标通道；
3. 输入增加背景残差通道，亦可切换为匹配滤波通道；
4. 模型改为 CNN-BiLSTM + Heatmap Head；
5. 损失函数改为 heatmap KL loss + normalized depth SmoothL1 loss；
6. 推理阶段使用固定全局门控，避免预测到 5 m 范围外的近场散射峰。

## 8. 建议调参顺序

第一轮建议保持默认配置先跑通。

如果模型仍然偏向近场散射峰，可以尝试：

```yaml
data:
  gate_min_ns: 34.0
  heatmap_sigma_ns: 1.5
training:
  depth_loss_weight: 0.1
```

如果训练不稳定，可以尝试：

```yaml
model:
  use_batch_norm: false
  dropout: 0.0
  lstm_dropout: 0.0
training:
  weight_decay: 0.0
```

如果显存不足，可以尝试：

```yaml
data:
  batch_size: 8
model:
  pool_every: [true, false, false]
```

模型会自动把输出插值回原始 bin 数，但定位精度可能略受影响。
