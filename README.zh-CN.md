# 语义分割 — 裂缝检测

基于 PyTorch 的增强 UNet++ 语义分割项目，专用于图像裂缝（Crack）检测。模型在标准 UNet++ 基础上加入了裂缝专用的 LTOM（细长物体增强）和 LCE（局部连通性增强）模块。

## 目录结构

```
├── train.py                 # 训练入口
├── predict.py               # 预测入口（支持单图/视频/批量/ONNX 模式）
├── unet.py                  # 预测封装类（模型加载 + 推理 + 可视化）
├── get_miou.py              # 计算验证集 mIoU 指标
├── json_to_dataset.py       # JSON 标注 → VOC 格式数据集转换
├── summary.py               # 打印模型结构摘要
├── parm.py                  # 打印模型参数量
│
├── nets/                    # 模型定义
│   ├── IMU.py               # 当前使用的增强 UNet++（LTOM + LCE + UpBilinear）
│   ├── UNet2Plus.py         # 标准 UNet++
│   └── ...                  # 训练辅助模块
│
├── utils/                   # 工具模块
│   ├── dataloader.py        # 数据加载 + 增强
│   ├── callbacks.py         # 训练回调（Loss 记录、mIoU 评估）
│   ├── utils_fit.py         # 单 epoch 训练逻辑
│   ├── utils_metrics.py     # 分割指标计算
│   └── utils.py             # 通用工具函数
│
├── data/                    # CrackII 数据集
│   ├── ImageSets/           # train.txt / val.txt
│   ├── JPEGImage/           # 原图（.jpg）
│   └── SegmentationClass/   # 标签（.png）
│
├── data1/                   # CrackI 数据集
│   ├── ImageSets/
│   ├── JPEGImage/
│   └── SegmentationClass/
│
├── data_sample/             # 测试用样例图片（predict.py 测试）
│
└── weight/                  # 预训练权重
    ├── crackI_best_epoch_weights.pth
    └── crackII_best_epoch_weights.pth
```

## 资源下载

- 预训练权重：[下载链接](https://ihepbox.ihep.ac.cn/ihepbox/index.php/apps/files/?dir=/weight&fileid=164783073)
- GIF时序数据：[下载链接](https://ihepbox.ihep.ac.cn/ihepbox/index.php/apps/files/?dir=/data&fileid=164782925)

## 环境要求

- Python 3.7+
- PyTorch 1.7+
- opencv-python, PIL, numpy, matplotlib, tqdm, scipy
- tensorboard（可选，用于训练可视化）

## 快速开始

### 1. 预测

使用 `data_sample/` 中的样例图片测试预测效果：

```bash
# 在 predict.py 中设置 mode = "predict" 单图模式后运行
python predict.py
```

可用模式：
- `predict` — 单张图片预测
- `dir_predict` — 批量预测文件夹


### 2. 训练

```bash
python train.py
```

训练前需在 `train.py` 中调整关键参数：
- `num_classes` — 类别数（背景 + 目标类别数）
- `dataset_path` — 数据集根目录
- `input_shape` — 输入尺寸
- `UnFreeze_Epoch` — 训练总轮数
- `save_dir` — 权重保存目录

## 数据集格式

数据目录需包含三个子目录：

```
data/
├── ImageSets/train.txt      # 每行一个图片名（不含扩展名）
├── ImageSets/val.txt
├── JPEGImage/xxx.jpg        # 原图
└── SegmentationClass/xxx.png # 标签（像素值 0=背景, 1=目标）
```
