# FIDFN

[![Paper](https://img.shields.io/badge/Paper-Online-blue)](http://manu46.magtech.com.cn/Jweb_prai/CN/abstract/abstract12908.shtml)

This repository contains the official PyTorch implementation of FIDFN.

## 环境要求

本项目在 Ubuntu 系统与 NVIDIA 显卡环境下测试通过。推荐环境如下：
- Python >= 3.8
- PyTorch >= 1.10.0
- torchvision >= 0.11.0
- numpy, einops, opencv-python等常规图像处理库

安装依赖库：
```bash
pip install -r requirements.txt
```

## 快速开始

### 1. 数据集准备
本文使用了 [CelebA](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) 和 [Helen](https://exposing.ai/helen/) 数据集作为训练集和测试集。

### 2. 训练
```bash
python train.py --gpus 2 --name fidfn --model fidfn \
    --Gnorm "bn" --lr 0.0002 --beta1 0.9 --scale_factor 8 --load_size 128 \
    --dataroot /path/to/datasets/CelebA_18k --dataset_name celeba --batch_size 32 --total_epochs 150 \
    --visual_freq 100 --print_freq 10 --save_latest_freq 500 #--continue_train
```
模型权重默认会在特定的迭代周期后自动保存至对应的实验输出目录下。

### 3. 测试与推理
在 Helen 数据集上进行测试：
```bash
python test.py --gpus 1 --model fidfn --name fidfn \
    --load_size 128 --dataset_name single --dataroot /path/to/datasets/test_datasets/Helen50/LR_x8_up/ \
    --pretrain_model_path ./check_points/FIDFN.pth \
    --save_as_dir results_helen/fidfn
```

在 CelebA 数据集上进行测试：
```bash
python test.py --gpus 1 --model fidfn --name fidfn \
    --load_size 128 --dataset_name single --dataroot /path/to/datasets/test_datasets/CelebA1000/LR_x8_up/ \
    --pretrain_model_path ./check_points/FIDFN.pth \
    --save_as_dir results_celeba/fidfn
```
