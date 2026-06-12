#!/usr/bin/env python3
# count_params.py
"""
统计 UnetPlusPlus 模型的参数量

用法:
    python count_params.py               # 默认 num_classes=3, deep_supervision=False
    python count_params.py --classes 1   # 自定义类别数
    python count_params.py --ds          # 开启 deep supervision
"""

import argparse
import torch

# ---------- ① 根据你的文件名修改 import ----------
# 假设模型定义保存在 unetpp.py 中
#from nets.AttentionUNet import UnetPlusPlus as Unet
# from nets.UNetPlusLight import UnetPlusPlus as Unet
from nets.UNet2Plus import UnetPlusPlus as Unet

# -----------------------------------------------

def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def main():
    parser = argparse.ArgumentParser(description="Count UnetPlusPlus params")
    parser.add_argument("--classes", type=int, default=3,
                        help="number of output classes")
    parser.add_argument("--ds", action="store_true",
                        help="enable deep supervision")
    args = parser.parse_args()

    # ② 创建模型；如果你有特定 backbone/pretrained 需求，在这里改
    model = Unet(num_classes=args.classes,
                         deep_supervision=args.ds)

    total, trainable = count_params(model)
    print(f"总参数量 (Total params)       : {total:,} "
          f"({total/1e6:.2f} M)")
    print(f"其中可训练参数 (Trainable) : {trainable:,} "
          f"({trainable/1e6:.2f} M)")


if __name__ == "__main__":
    main()
