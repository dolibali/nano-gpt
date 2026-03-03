"""
Transformer Block实现

这个模块实现了Transformer的核心构建块：
1. 前馈神经网络（Feed Forward Network）
2. Transformer Block（组合注意力和前馈网络）

每个Transformer Block包含：
- 多头自注意力层
- 层归一化（Layer Normalization）
- 前馈神经网络
- 残差连接（Residual Connection）

结构如下：
    x ──► LayerNorm ──► Attention ──► + ──► LayerNorm ──► FFN ──► + ──► 输出
    │                                 │                            │
    └─────────────────────────────────┘                            │
                                   └──────────────────────────────┘
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from .attention import CausalSelfAttention


class LayerNorm(nn.Module):
    """
    层归一化（Layer Normalization）
    
    层归一化对每个样本的所有特征进行归一化，使其均值为0，方差为1。
    这有助于稳定训练过程，使模型更容易学习。
    
    与BatchNorm不同，LayerNorm不依赖于批次大小，
    因此非常适合用于小批量训练和序列模型。
    
    公式：
        y = (x - mean) / sqrt(var + eps) * gamma + beta
    
    参数:
        d_model: 归一化的特征维度
        eps: 防止除零的小常数
    """
    
    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        
        # 可学习的缩放和偏移参数
        self.weight = nn.Parameter(torch.ones(d_model))
        self.bias = nn.Parameter(torch.zeros(d_model))
        
        self.eps = eps
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        参数:
            x: 输入张量 (..., d_model)
        
        返回:
            归一化后的张量 (..., d_model)
        """
        # 计算均值和方差（在最后一个维度上）
        mean = x.mean(-1, keepdim=True)
        var = x.var(-1, keepdim=True, unbiased=False)
        
        # 归一化
        x_norm = (x - mean) / torch.sqrt(var + self.eps)
        
        # 缩放和偏移
        return self.weight * x_norm + self.bias


class FeedForward(nn.Module):
    """
    前馈神经网络（Feed Forward Network）
    
    这是Transformer中的位置级前馈网络，对每个位置独立应用相同的变换。
    
    结构：
        Linear(d_model -> 4*d_model) -> GELU -> Linear(4*d_model -> d_model) -> Dropout
    
    注意：
    - 隐藏层维度通常是输入维度的4倍
    - 使用GELU激活函数（比ReLU更平滑）
    
    参数:
        d_model: 输入和输出的维度
        d_ff: 隐藏层维度（默认为4 * d_model）
        dropout: Dropout比率
    """
    
    def __init__(self, d_model: int, d_ff: Optional[int] = None, dropout: float = 0.1):
        super().__init__()
        
        if d_ff is None:
            d_ff = 4 * d_model  # 默认隐藏层维度是输入的4倍
        
        self.c_fc = nn.Linear(d_model, d_ff)    # 扩展层
        self.gelu = nn.GELU()                    # 激活函数
        self.c_proj = nn.Linear(d_ff, d_model)   # 投影回原维度
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        参数:
            x: 输入张量 (batch_size, seq_len, d_model)
        
        返回:
            输出张量 (batch_size, seq_len, d_model)
        """
        x = self.c_fc(x)        # (B, T, d_ff)
        x = self.gelu(x)        # (B, T, d_ff)
        x = self.c_proj(x)      # (B, T, d_model)
        x = self.dropout(x)     # (B, T, d_model)
        return x


class TransformerBlock(nn.Module):
    """
    Transformer Block
    
    这是GPT的基本构建块，包含：
    1. 带残差连接的多头自注意力
    2. 带残差连接的前馈网络
    3. 两个层归一化
    
    使用Pre-LN结构（先归一化再计算）：
        x + Attention(LayerNorm(x))
        x + FFN(LayerNorm(x))
    
    这种结构比Post-LN更稳定，更容易训练。
    
    参数:
        d_model: 模型维度
        n_heads: 注意力头数
        d_ff: 前馈网络隐藏层维度
        block_size: 最大序列长度
        dropout: Dropout比率
    """
    
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: Optional[int] = None,
        block_size: int = 256,
        dropout: float = 0.1
    ):
        super().__init__()
        
        # 层归一化
        self.ln_1 = LayerNorm(d_model)
        self.ln_2 = LayerNorm(d_model)
        
        # 多头自注意力
        self.attn = CausalSelfAttention(
            d_model=d_model,
            n_heads=n_heads,
            block_size=block_size,
            dropout=dropout
        )
        
        # 前馈网络
        self.ffn = FeedForward(
            d_model=d_model,
            d_ff=d_ff,
            dropout=dropout
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        参数:
            x: 输入张量 (batch_size, seq_len, d_model)
        
        返回:
            输出张量 (batch_size, seq_len, d_model)
        """
        # 注意力子层 + 残差连接
        x = x + self.attn(self.ln_1(x))
        
        # 前馈网络子层 + 残差连接
        x = x + self.ffn(self.ln_2(x))
        
        return x


# 测试代码
if __name__ == "__main__":
    print("=" * 60)
    print("测试层归一化")
    print("=" * 60)
    
    ln = LayerNorm(d_model=64)
    x = torch.randn(2, 16, 64)
    y = ln(x)
    
    print(f"输入形状: {x.shape}")
    print(f"输出形状: {y.shape}")
    print(f"归一化后均值: {y.mean(-1).mean():.6f} (应接近0)")
    print(f"归一化后方差: {y.var(-1).mean():.6f} (应接近1)")
    
    print("\n" + "=" * 60)
    print("测试前馈网络")
    print("=" * 60)
    
    ffn = FeedForward(d_model=64, dropout=0.0)
    y = ffn(x)
    
    print(f"输入形状: {x.shape}")
    print(f"输出形状: {y.shape}")
    print(f"参数数量: {sum(p.numel() for p in ffn.parameters()):,}")
    
    print("\n" + "=" * 60)
    print("测试Transformer Block")
    print("=" * 60)
    
    block = TransformerBlock(
        d_model=64,
        n_heads=4,
        block_size=256,
        dropout=0.0
    )
    
    y = block(x)
    
    print(f"输入形状: {x.shape}")
    print(f"输出形状: {y.shape}")
    print(f"参数数量: {sum(p.numel() for p in block.parameters()):,}")
    
    print("\n✅ 所有组件测试通过！")
