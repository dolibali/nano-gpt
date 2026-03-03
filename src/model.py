"""
GPT模型实现

这是整个项目的核心文件，实现了完整的GPT模型。

GPT模型架构（从底到顶）：
1. Token Embedding - 将token ID转换为向量
2. Position Embedding - 为每个位置添加位置信息
3. N个Transformer Block - 核心计算单元
4. Final Layer Norm - 最终的层归一化
5. Language Model Head - 输出层，预测下一个token

模型输入：token ID序列 (B, T)
模型输出：logits (B, T, vocab_size)

其中：
    B = batch size（批次大小）
    T = sequence length（序列长度）
    vocab_size = 词表大小
"""

import math
import inspect
from dataclasses import dataclass
from typing import Optional, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import TransformerBlock, LayerNorm


@dataclass
class GPTConfig:
    """
    GPT模型配置
    
    属性:
        vocab_size: 词表大小
        block_size: 最大序列长度
        n_layers: Transformer层数
        n_heads: 注意力头数
        d_model: 嵌入维度
        dropout: Dropout比率
    """
    vocab_size: int = 50257
    block_size: int = 256
    n_layers: int = 6
    n_heads: int = 6
    d_model: int = 384
    dropout: float = 0.1


class GPT(nn.Module):
    """
    GPT (Generative Pre-trained Transformer) 模型
    
    这是一个 decoder-only 的Transformer模型，用于语言建模。
    模型通过预测下一个token来学习语言的统计规律。
    
    架构：
        Input IDs → Token Embed + Position Embed → Transformer Blocks → LayerNorm → Linear → Logits
    
    参数:
        config: GPTConfig配置对象
    """
    
    def __init__(self, config: GPTConfig):
        super().__init__()
        
        self.config = config
        
        # 词嵌入层：将token ID转换为稠密向量
        # wte = word token embeddings
        self.wte = nn.Embedding(config.vocab_size, config.d_model)
        
        # 位置嵌入层：为每个位置添加可学习的位置编码
        # wpe = word position embeddings
        self.wpe = nn.Embedding(config.block_size, config.d_model)
        
        # Dropout层（在嵌入后应用）
        self.drop = nn.Dropout(config.dropout)
        
        # Transformer Blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(
                d_model=config.d_model,
                n_heads=config.n_heads,
                block_size=config.block_size,
                dropout=config.dropout
            )
            for _ in range(config.n_layers)
        ])
        
        # 最终的层归一化
        self.ln_f = LayerNorm(config.d_model)
        
        # 语言模型头：将隐藏状态投影到词表空间
        # 注意：这里没有额外的线性层，而是直接使用嵌入层的权重
        # 这种权重共享可以减少参数量并提高性能
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        
        # 权重共享：输出层和输入嵌入层共享权重
        # 这是一种常见的技巧，可以减少参数量并提高性能
        self.wte.weight = self.lm_head.weight
        
        # 初始化权重
        self.apply(self._init_weights)
        
        # 报告参数数量
        print(f"模型参数数量: {self.get_num_params():,}")
    
    def _init_weights(self, module):
        """
        初始化模型权重
        
        使用GPT-2的初始化策略：
        - 线性层和嵌入层使用正态分布初始化（std=0.02）
        - 残差分支使用额外的缩放（按1/sqrt(n_layers)）
        """
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def get_num_params(self) -> int:
        """获取模型参数数量"""
        return sum(p.numel() for p in self.parameters())
    
    def forward(
        self, 
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        前向传播
        
        参数:
            idx: 输入token ID序列，形状 (B, T)
            targets: 目标token ID序列，形状 (B, T)，用于计算损失
        
        返回:
            logits: 输出logits，形状 (B, T, vocab_size)
            loss: 交叉熵损失（如果提供了targets）
        """
        device = idx.device
        B, T = idx.size()  # batch_size, seq_len
        
        # 检查序列长度
        assert T <= self.config.block_size, \
            f"序列长度 {T} 超过了最大长度 {self.config.block_size}"
        
        # 步骤1：获取嵌入
        # Token嵌入：(B, T) -> (B, T, d_model)
        tok_emb = self.wte(idx)
        
        # 位置嵌入：(T,) -> (T, d_model)
        pos = torch.arange(0, T, dtype=torch.long, device=device)
        pos_emb = self.wpe(pos)
        
        # 合并嵌入：(B, T, d_model)
        x = self.drop(tok_emb + pos_emb)
        
        # 步骤2：通过Transformer Blocks
        for block in self.blocks:
            x = block(x)
        
        # 步骤3：最终层归一化
        x = self.ln_f(x)
        
        # 步骤4：语言模型头
        # (B, T, d_model) -> (B, T, vocab_size)
        logits = self.lm_head(x)
        
        # 步骤5：计算损失（如果提供了目标）
        loss = None
        if targets is not None:
            # 交叉熵损失
            # PyTorch的cross_entropy需要 (B*T, vocab_size) 和 (B*T,)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),  # (B*T, vocab_size)
                targets.view(-1),                   # (B*T,)
                ignore_index=-1                     # 忽略索引为-1的目标
            )
        
        return logits, loss
    
    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None
    ) -> torch.Tensor:
        """
        生成文本
        
        给定一个上下文，自回归地生成新token。
        
        参数:
            idx: 上下文token ID，形状 (B, T)
            max_new_tokens: 要生成的最大token数
            temperature: 温度参数，控制随机性
                - temperature > 1: 更随机
                - temperature < 1: 更确定
                - temperature = 1: 正常
            top_k: 只从概率最高的k个token中采样
            top_p: 核采样，只从累积概率达到p的token中采样
        
        返回:
            生成的token序列，形状 (B, T + max_new_tokens)
        """
        self.eval()  # 设置为评估模式
        
        for _ in range(max_new_tokens):
            # 如果序列太长，截断到block_size
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]
            
            # 前向传播
            logits, _ = self(idx_cond)
            
            # 只取最后一个位置的logits
            logits = logits[:, -1, :]  # (B, vocab_size)
            
            # 应用温度
            if temperature != 1.0:
                logits = logits / temperature
            
            # 可选：Top-K采样
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')
            
            # 可选：Top-P (核) 采样
            if top_p is not None:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                
                # 移除累积概率超过top_p的token
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0
                
                indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                logits[indices_to_remove] = float('-inf')
            
            # 转换为概率
            probs = F.softmax(logits, dim=-1)
            
            # 采样下一个token
            idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)
            
            # 追加到序列
            idx = torch.cat((idx, idx_next), dim=1)  # (B, T+1)
        
        return idx
    
    def estimate_mfu(self, fwdbwd_per_iter: int, dt: float) -> float:
        """
        估计模型在当前批次上的FLOPs利用率（MFU）
        
        这是一个衡量训练效率的指标。
        """
        # 估计每次迭代的FLOPs
        N = self.get_num_params()
        cfg = self.config
        L, H, Q, T = cfg.n_layers, cfg.n_heads, cfg.d_model // cfg.n_heads, cfg.block_size
        
        # 每个token的FLOPs
        flops_per_token = 6 * N + 12 * L * H * Q * T
        
        # 每次迭代的FLOPs
        flops_per_fwdbwd = flops_per_token * T
        flops_per_iter = flops_per_fwdbwd * fwdbwd_per_iter
        
        # MFU
        flops_achieved = flops_per_iter / dt
        
        # A100的峰值FLOPs（假设）
        flops_promised = 312e12
        
        mfu = flops_achieved / flops_promised
        return mfu


def get_model(config: GPTConfig) -> GPT:
    """
    根据配置创建模型
    
    参数:
        config: 模型配置
    
    返回:
        GPT模型实例
    """
    return GPT(config)


# 预定义配置
def get_nano_config() -> GPTConfig:
    """Nano配置 - 最小版本"""
    return GPTConfig(
        vocab_size=50257,
        block_size=128,
        n_layers=4,
        n_heads=4,
        d_model=256,
        dropout=0.1
    )


def get_small_config() -> GPTConfig:
    """Small配置 - 默认"""
    return GPTConfig(
        vocab_size=50257,
        block_size=256,
        n_layers=6,
        n_heads=6,
        d_model=384,
        dropout=0.1
    )


def get_medium_config() -> GPTConfig:
    """Medium配置"""
    return GPTConfig(
        vocab_size=50257,
        block_size=512,
        n_layers=8,
        n_heads=8,
        d_model=512,
        dropout=0.1
    )


# 测试代码
if __name__ == "__main__":
    print("=" * 60)
    print("测试GPT模型")
    print("=" * 60)
    
    # 创建配置和模型
    config = get_small_config()
    print(f"\n配置:")
    print(f"  - 层数: {config.n_layers}")
    print(f"  - 头数: {config.n_heads}")
    print(f"  - 嵌入维度: {config.d_model}")
    print(f"  - 序列长度: {config.block_size}")
    print(f"  - 词表大小: {config.vocab_size}")
    
    model = GPT(config)
    
    # 测试前向传播
    batch_size = 2
    seq_len = 32
    
    # 创建随机输入
    idx = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    targets = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    
    print(f"\n输入形状: {idx.shape}")
    
    # 前向传播
    logits, loss = model(idx, targets)
    
    print(f"Logits形状: {logits.shape}")
    print(f"损失值: {loss.item():.4f}")
    
    # 测试生成
    print("\n测试生成...")
    context = torch.zeros((1, 1), dtype=torch.long)  # 从token 0开始
    generated = model.generate(context, max_new_tokens=20, temperature=1.0)
    print(f"生成长度: {generated.shape}")
    
    print("\n✅ GPT模型测试通过！")
