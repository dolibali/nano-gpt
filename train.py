"""
Nano-GPT 训练脚本

这是模型训练的主脚本，包含：
- 数据加载
- 模型初始化
- 训练循环
- 模型保存

使用方法:
    python train.py                    # 使用默认配置
    python train.py --config nano      # 使用nano配置
    python train.py --config small     # 使用small配置
    python train.py --max_iters 10000  # 自定义训练迭代次数
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# 添加项目根目录到路径
sys.path.append(str(Path(__file__).parent))

from src.model import GPT, GPTConfig, get_nano_config, get_small_config, get_medium_config
from src.tokenizer import CharacterTokenizer, BPETokenizer
from src.utils import (
    get_device,
    set_seed,
    create_dataloader,
    LearningRateScheduler,
    estimate_loss,
    ProgressLogger,
    format_time,
    count_parameters
)


@dataclass
class TrainingConfig:
    """训练配置"""
    # 数据
    data_path: str = "data/processed"
    tokenizer_type: str = "char"  # "char" 或 "bpe"
    
    # 训练
    batch_size: int = 32  # 减少批次大小以节省内存
    max_iters: int = 5000
    eval_interval: int = 500
    eval_iters: int = 10  # 减少评估迭代次数，加快评估速度
    
    # 优化器
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    
    # 学习率调度
    warmup_iters: int = 100
    min_lr: float = 3e-5
    
    # 检查点
    checkpoint_dir: str = "checkpoints"
    save_interval: int = 1000
    
    # 其他
    seed: int = 42
    device: str = "auto"  # "auto", "mps", "cuda", "cpu"


def load_data(config: TrainingConfig) -> tuple:
    """
    加载训练数据
    
    参数:
        config: 训练配置
    
    返回:
        (train_data, val_data, tokenizer, vocab_size)
    """
    processed_dir = config.data_path
    
    # 根据分词器类型选择文件
    if config.tokenizer_type == "char":
        train_file = os.path.join(processed_dir, "train_char.bin")
        val_file = os.path.join(processed_dir, "val_char.bin")
        tokenizer_file = os.path.join(processed_dir, "tokenizer_char.json")
        
        # 加载分词器
        tokenizer = CharacterTokenizer.load(tokenizer_file)
    else:
        train_file = os.path.join(processed_dir, "train_bpe.bin")
        val_file = os.path.join(processed_dir, "val_bpe.bin")
        tokenizer = BPETokenizer(encoding_name="gpt2")
    
    # 加载数据
    print(f"加载训练数据: {train_file}")
    train_data = np.fromfile(train_file, dtype=np.uint16)
    
    print(f"加载验证数据: {val_file}")
    val_data = np.fromfile(val_file, dtype=np.uint16)
    
    print(f"训练集大小: {len(train_data):,} tokens")
    print(f"验证集大小: {len(val_data):,} tokens")
    
    return train_data, val_data, tokenizer, tokenizer.vocab_size


def create_optimizer(model: nn.Module, config: TrainingConfig, device: torch.device) -> torch.optim.Optimizer:
    """
    创建优化器
    
    使用AdamW优化器，并对不同参数应用不同的权重衰减。
    
    参数:
        model: 模型
        config: 训练配置
        device: 计算设备
    
    返回:
        优化器
    """
    # 分离需要权重衰减和不需要权重衰减的参数
    decay_params = []
    no_decay_params = []
    
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        
        # 偏置项和层归一化参数不使用权重衰减
        if name.endswith('.bias') or 'ln' in name or 'layer_norm' in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    
    optim_groups = [
        {"params": decay_params, "weight_decay": config.weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0}
    ]
    
    # 使用AdamW优化器
    # CUDA支持fused版本，可以加速训练
    fused = device.type == 'cuda'
    optimizer = torch.optim.AdamW(
        optim_groups,
        lr=config.learning_rate,
        betas=(config.beta1, config.beta2),
        fused=fused
    )
    
    if fused:
        print("使用 fused AdamW 优化器 (CUDA加速)")
    
    return optimizer


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    config: TrainingConfig,
    model_config: GPTConfig,
    path: str
) -> None:
    """保存检查点"""
    checkpoint = {
        'iteration': iteration,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'model_config': asdict(model_config),
        'training_config': asdict(config)
    }
    torch.save(checkpoint, path)
    print(f"检查点已保存: {path}")


def load_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None
) -> int:
    """加载检查点"""
    checkpoint = torch.load(path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    return checkpoint['iteration']


def train(config: TrainingConfig, model_config: GPTConfig, resume_from: Optional[str] = None) -> None:
    """
    训练主函数
    
    参数:
        config: 训练配置
        model_config: 模型配置
        resume_from: 恢复训练的检查点路径
    """
    print("=" * 60)
    print("Nano-GPT 训练")
    print("=" * 60)
    
    # 设置随机种子
    set_seed(config.seed)
    
    # 设置设备
    if config.device == "auto":
        device = get_device()
    else:
        device = torch.device(config.device)
    print(f"使用设备: {device}")
    
    # 加载数据
    print("\n加载数据...")
    train_data, val_data, tokenizer, vocab_size = load_data(config)
    
    # 更新模型配置的词表大小
    model_config.vocab_size = vocab_size
    
    # 创建数据加载器
    train_loader = create_dataloader(
        train_data,
        block_size=model_config.block_size,
        batch_size=config.batch_size,
        shuffle=True
    )
    val_loader = create_dataloader(
        val_data,
        block_size=model_config.block_size,
        batch_size=config.batch_size,
        shuffle=False
    )
    
    # 创建模型
    print("\n创建模型...")
    model = GPT(model_config)
    model = model.to(device)
    
    print(f"模型参数数量: {count_parameters(model):,}")
    
    # 创建优化器
    optimizer = create_optimizer(model, config, device)
    
    # 创建学习率调度器
    lr_scheduler = LearningRateScheduler(
        learning_rate=config.learning_rate,
        warmup_iters=config.warmup_iters,
        max_iters=config.max_iters,
        min_lr=config.min_lr
    )
    
    # 创建检查点目录
    os.makedirs(config.checkpoint_dir, exist_ok=True)
    
    # 恢复训练
    start_iter = 0
    if resume_from is not None:
        if os.path.exists(resume_from):
            print(f"\n从检查点恢复: {resume_from}")
            start_iter = load_checkpoint(resume_from, model, optimizer)
            print(f"从迭代 {start_iter} 继续训练")
        else:
            print(f"警告: 检查点文件不存在 {resume_from}")
    
    # 创建进度日志
    logger = ProgressLogger(
        total_iters=config.max_iters,
        log_interval=100
    )
    
    # 训练循环
    print("\n开始训练...")
    print("=" * 60)
    
    train_iter = iter(train_loader)
    best_val_loss = float('inf')
    
    start_time = time.time()
    
    # 首次预热（MPS/CUDA第一次运行可能较慢）
    print("预热模型...")
    warmup_x, warmup_y = next(train_iter)
    warmup_x, warmup_y = warmup_x.to(device), warmup_y.to(device)
    with torch.no_grad():
        _ = model(warmup_x)
    print("预热完成，开始训练循环\n")
    
    # 重新创建迭代器
    train_iter = iter(train_loader)
    
    for iteration in range(start_iter, config.max_iters):
        # 评估
        if iteration % config.eval_interval == 0 or iteration == config.max_iters - 1:
            print(f"评估中... (迭代 {iteration})")
            losses = estimate_loss(
                model, train_loader, val_loader,
                config.eval_iters, device
            )
            
            print(f"\n迭代 {iteration}:")
            print(f"  训练损失: {losses['train']:.4f}")
            print(f"  验证损失: {losses['val']:.4f}")
            print(f"  困惑度: {np.exp(losses['val']):.2f}")
            
            # 保存最佳模型
            if losses['val'] < best_val_loss:
                best_val_loss = losses['val']
                best_path = os.path.join(config.checkpoint_dir, "best_model.pt")
                save_checkpoint(model, optimizer, iteration, config, model_config, best_path)
        
        # 获取学习率
        lr = lr_scheduler.get_lr(iteration)
        
        # 更新优化器学习率
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        
        # 获取批次数据
        try:
            x, y = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            x, y = next(train_iter)
        
        x, y = x.to(device), y.to(device)
        
        # 前向传播
        logits, loss = model(x, y)
        
        # 反向传播
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        
        # 梯度裁剪
        if config.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        
        # 更新参数
        optimizer.step()
        
        # 日志（每10次迭代打印一次，更频繁的反馈）
        if iteration % 10 == 0:
            elapsed = time.time() - start_time
            print(f"迭代 {iteration}/{config.max_iters} | 损失: {loss.item():.4f} | LR: {lr:.2e} | 时间: {elapsed:.1f}s")
        
        # 保存检查点
        if iteration > 0 and iteration % config.save_interval == 0:
            checkpoint_path = os.path.join(
                config.checkpoint_dir, 
                f"checkpoint_{iteration}.pt"
            )
            save_checkpoint(model, optimizer, iteration, config, model_config, checkpoint_path)
    
    # 训练完成
    total_time = time.time() - start_time
    print("\n" + "=" * 60)
    print("训练完成!")
    print(f"总训练时间: {format_time(total_time)}")
    print(f"最佳验证损失: {best_val_loss:.4f}")
    print(f"最佳困惑度: {np.exp(best_val_loss):.2f}")
    print("=" * 60)
    
    # 保存最终模型
    final_path = os.path.join(config.checkpoint_dir, "final_model.pt")
    save_checkpoint(model, optimizer, config.max_iters, config, model_config, final_path)
    
    print(f"\n模型已保存到: {config.checkpoint_dir}")
    print("下一步: 运行 python generate.py 生成文本")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="Nano-GPT 训练脚本")
    
    # 模型配置
    parser.add_argument(
        "--config", 
        type=str, 
        default="small",
        choices=["nano", "small", "medium"],
        help="模型配置"
    )
    
    # 训练参数
    parser.add_argument("--batch_size", type=int, default=64, help="批次大小")
    parser.add_argument("--max_iters", type=int, default=5000, help="最大迭代次数")
    parser.add_argument("--learning_rate", type=float, default=3e-4, help="学习率")
    parser.add_argument("--eval_interval", type=int, default=500, help="评估间隔")
    
    # 数据参数
    parser.add_argument(
        "--tokenizer", 
        type=str, 
        default="char",
        choices=["char", "bpe"],
        help="分词器类型"
    )
    
    # 其他
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--device", type=str, default="auto", help="设备")
    
    # 恢复训练
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="从检查点恢复训练的路径（例如: checkpoints/checkpoint_1000.pt）"
    )
    
    args = parser.parse_args()
    
    # 获取模型配置
    if args.config == "nano":
        model_config = get_nano_config()
    elif args.config == "medium":
        model_config = get_medium_config()
    else:
        model_config = get_small_config()
    
    # 创建训练配置
    training_config = TrainingConfig(
        batch_size=args.batch_size,
        max_iters=args.max_iters,
        learning_rate=args.learning_rate,
        eval_interval=args.eval_interval,
        tokenizer_type=args.tokenizer,
        seed=args.seed,
        device=args.device
    )
    
    # 开始训练
    train(training_config, model_config, resume_from=args.resume)


if __name__ == "__main__":
    main()
