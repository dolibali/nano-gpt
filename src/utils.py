"""
工具函数

这个模块包含了一些常用的工具函数：
- 设备检测（MPS/CUDA/CPU）
- 数据加载
- 学习率调度
- 日志记录
"""

import os
import sys
import time
import math
import random
from typing import List, Tuple, Optional, Iterator
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np


def get_device() -> torch.device:
    """
    自动检测并返回最佳设备
    
    优先级：CUDA (NVIDIA) > MPS (Apple Silicon) > CPU
    
    返回:
        torch.device对象
    """
    if torch.cuda.is_available():
        print(f"使用设备: CUDA ({torch.cuda.get_device_name(0)})")
        print(f"CUDA版本: {torch.version.cuda}")
        print(f"显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        print("使用设备: MPS (Apple Silicon)")
        return torch.device("mps")
    else:
        print("使用设备: CPU")
        return torch.device("cpu")


def set_seed(seed: int = 42) -> None:
    """
    设置随机种子以确保可重复性
    
    参数:
        seed: 随机种子
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


@dataclass
class DataLoaderOutput:
    """数据加载器输出"""
    x: torch.Tensor  # 输入序列
    y: torch.Tensor  # 目标序列


class TextDataset(Dataset):
    """
    文本数据集
    
    将文本数据转换为训练样本，每个样本是一个固定长度的序列。
    目标是预测下一个token。
    
    参数:
        data: token ID数组
        block_size: 序列长度
    """
    
    def __init__(self, data: np.ndarray, block_size: int):
        self.data = data
        self.block_size = block_size
        
    def __len__(self) -> int:
        # 可用的样本数量
        return len(self.data) - self.block_size
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        获取一个样本
        
        返回:
            x: 输入序列 (block_size,)
            y: 目标序列 (block_size,) - x向后偏移一位
        """
        x = torch.from_numpy(self.data[idx:idx + self.block_size].astype(np.int64))
        y = torch.from_numpy(self.data[idx + 1:idx + self.block_size + 1].astype(np.int64))
        return x, y


def create_dataloader(
    data: np.ndarray,
    block_size: int,
    batch_size: int,
    shuffle: bool = True
) -> DataLoader:
    """
    创建数据加载器
    
    参数:
        data: token ID数组
        block_size: 序列长度
        batch_size: 批次大小
        shuffle: 是否打乱数据
    
    返回:
        DataLoader对象
    """
    dataset = TextDataset(data, block_size)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,  # MPS/CUDA可能需要设置为0
        pin_memory=False
    )


class LearningRateScheduler:
    """
    学习率调度器
    
    实现带预热的余弦退火学习率调度：
    1. 预热阶段：学习率从0线性增加到learning_rate
    2. 余弦退火：学习率按余弦曲线衰减到min_lr
    
    参数:
        learning_rate: 峰值学习率
        warmup_iters: 预热迭代次数
        max_iters: 总迭代次数
        min_lr: 最小学习率
    """
    
    def __init__(
        self,
        learning_rate: float,
        warmup_iters: int,
        max_iters: int,
        min_lr: float = 0.0
    ):
        self.learning_rate = learning_rate
        self.warmup_iters = warmup_iters
        self.max_iters = max_iters
        self.min_lr = min_lr
        
    def get_lr(self, it: int) -> float:
        """
        获取当前迭代的学习率
        
        参数:
            it: 当前迭代次数
        
        返回:
            当前学习率
        """
        # 预热阶段
        if it < self.warmup_iters:
            return self.learning_rate * it / self.warmup_iters
        
        # 余弦退火阶段
        if it > self.max_iters:
            return self.min_lr
        
        # 余弦衰减
        decay_ratio = (it - self.warmup_iters) / (self.max_iters - self.warmup_iters)
        coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
        return self.min_lr + coeff * (self.learning_rate - self.min_lr)


@torch.no_grad()
def estimate_loss(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    eval_iters: int,
    device: torch.device
) -> dict:
    """
    估计训练和验证损失
    
    参数:
        model: 模型
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器
        eval_iters: 评估迭代次数
        device: 设备
    
    返回:
        {'train': train_loss, 'val': val_loss}
    """
    model.eval()
    
    losses = {}
    
    for split, loader in [('train', train_loader), ('val', val_loader)]:
        total_loss = 0.0
        count = 0
        
        for i, (x, y) in enumerate(loader):
            if i >= eval_iters:
                break
            
            print(f"  评估 {split} 批次 {i+1}/{eval_iters}...", end='\r')
            x, y = x.to(device), y.to(device)
            
            with torch.no_grad():
                _, loss = model(x, y)
            total_loss += loss.item()
            count += 1
        
        losses[split] = total_loss / count if count > 0 else float('inf')
        print(f"  {split} 评估完成: {losses[split]:.4f}          ")
    
    model.train()
    return losses


def format_time(seconds: float) -> str:
    """
    格式化时间
    
    参数:
        seconds: 秒数
    
    返回:
        格式化的时间字符串
    """
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.1f}m"
    else:
        hours = seconds / 3600
        return f"{hours:.1f}h"


def count_parameters(model: nn.Module) -> int:
    """
    计算模型参数数量
    
    参数:
        model: 模型
    
    返回:
        参数数量
    """
    return sum(p.numel() for p in model.parameters())


def get_parameter_info(model: nn.Module) -> str:
    """
    获取模型参数信息
    
    参数:
        model: 模型
    
    返回:
        参数信息字符串
    """
    total = count_parameters(model)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return f"总参数: {total:,} | 可训练: {trainable:,}"


class ProgressLogger:
    """
    训练进度日志记录器
    
    参数:
        total_iters: 总迭代次数
        log_interval: 日志打印间隔
    """
    
    def __init__(self, total_iters: int, log_interval: int = 100):
        self.total_iters = total_iters
        self.log_interval = log_interval
        self.start_time = time.time()
        self.iter_times: List[float] = []
        
    def log(self, it: int, loss: float, lr: float, **kwargs) -> None:
        """
        记录日志
        
        参数:
            it: 当前迭代
            loss: 当前损失
            lr: 当前学习率
            **kwargs: 其他要记录的指标
        """
        if it % self.log_interval == 0 or it == self.total_iters - 1:
            elapsed = time.time() - self.start_time
            iters_per_sec = (it + 1) / elapsed if elapsed > 0 else 0
            
            # 估计剩余时间
            remaining = (self.total_iters - it - 1) / iters_per_sec if iters_per_sec > 0 else 0
            
            msg = f"迭代 {it}/{self.total_iters} | " \
                  f"损失: {loss:.4f} | " \
                  f"LR: {lr:.2e} | " \
                  f"速度: {iters_per_sec:.2f} it/s | " \
                  f"剩余: {format_time(remaining)}"
            
            # 添加其他指标
            for key, value in kwargs.items():
                msg += f" | {key}: {value:.4f}"
            
            print(msg)
    
    def reset(self) -> None:
        """重置计时器"""
        self.start_time = time.time()


# 测试代码
if __name__ == "__main__":
    print("=" * 60)
    print("测试工具函数")
    print("=" * 60)
    
    # 测试设备检测
    print("\n设备检测:")
    device = get_device()
    
    # 测试随机种子
    print("\n设置随机种子...")
    set_seed(42)
    print(f"随机数: {random.random():.4f}")
    
    # 测试学习率调度器
    print("\n学习率调度器测试:")
    scheduler = LearningRateScheduler(
        learning_rate=3e-4,
        warmup_iters=100,
        max_iters=1000,
        min_lr=3e-5
    )
    
    for it in [0, 50, 100, 500, 1000]:
        lr = scheduler.get_lr(it)
        print(f"  迭代 {it}: LR = {lr:.2e}")
    
    # 测试数据加载器
    print("\n数据加载器测试:")
    data = np.arange(1000)  # 简单的测试数据
    loader = create_dataloader(data, block_size=32, batch_size=4, shuffle=True)
    
    for x, y in loader:
        print(f"  输入形状: {x.shape}, 目标形状: {y.shape}")
        break
    
    # 测试进度日志
    print("\n进度日志测试:")
    logger = ProgressLogger(total_iters=10, log_interval=2)
    for i in range(10):
        logger.log(i, loss=0.5, lr=3e-4)
    
    print("\n✅ 工具函数测试通过！")
