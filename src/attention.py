"""
注意力机制实现

这个模块实现了Transformer中的核心组件：多头自注意力机制（Multi-Head Self-Attention）。

注意力机制是Transformer的灵魂，它允许模型在处理每个位置时，
都能够关注到序列中的所有其他位置，从而捕获长距离依赖关系。

数学公式：
    Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) * V
    
其中：
    - Q (Query): 查询矩阵
    - K (Key): 键矩阵  
    - V (Value): 值矩阵
    - d_k: 键向量的维度
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class MultiHeadAttention(nn.Module):
    """
    多头自注意力机制
    
    多头注意力的核心思想是将输入分割成多个"头"，每个头独立计算注意力，
    然后将所有头的输出拼接起来。这样可以让模型同时关注不同位置的不同表示子空间。
    
    工作流程：
    1. 将输入X通过三个线性层投影得到Q、K、V
    2. 将Q、K、V分割成多个头
    3. 每个头独立计算缩放点积注意力
    4. 将所有头的输出拼接
    5. 通过最终的线性层得到输出
    
    参数:
        d_model: 模型的嵌入维度
        n_heads: 注意力头的数量
        dropout: Dropout比率
    """
    
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        
        assert d_model % n_heads == 0, "d_model必须能被n_heads整除"
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads  # 每个头的维度
        
        # Q、K、V的线性投影层（合并为一个大的线性层以提高效率）
        # 这是一个优化技巧：用一个大的线性层代替三个小的线性层
        self.c_attn = nn.Linear(d_model, 3 * d_model)
        
        # 输出的线性投影层
        self.c_proj = nn.Linear(d_model, d_model)
        
        # Dropout层
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        
        # 因果掩码：确保位置i只能关注位置0到i
        # 这个掩码在forward中动态创建，因为需要根据输入序列长度调整
        
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        前向传播
        
        参数:
            x: 输入张量，形状为 (batch_size, seq_len, d_model)
            mask: 可选的注意力掩码，形状为 (seq_len, seq_len)
        
        返回:
            输出张量，形状为 (batch_size, seq_len, d_model)
        """
        B, T, C = x.size()  # batch_size, seq_len, d_model
        
        # 步骤1：计算Q、K、V
        # 将输入投影到Q、K、V空间
        qkv = self.c_attn(x)  # (B, T, 3*C)
        
        # 分割成Q、K、V
        q, k, v = qkv.split(self.d_model, dim=2)  # 各自形状: (B, T, C)
        
        # 步骤2：重塑为多头形式
        # 将d_model维度分割成n_heads个head_dim维度
        # (B, T, n_heads, head_dim) -> (B, n_heads, T, head_dim)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        
        # 步骤3：计算缩放点积注意力
        # attention = softmax(QK^T / sqrt(d_k)) * V
        
        # QK^T: (B, n_heads, T, head_dim) @ (B, n_heads, head_dim, T) -> (B, n_heads, T, T)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        
        # 应用因果掩码（Causal Mask）
        # 在GPT中，每个位置只能看到它之前的位置
        if mask is None:
            # 创建下三角掩码
            # mask[i, j] = True 表示位置i不应该关注位置j
            mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
        
        # 将掩码为True的位置设置为负无穷，这样softmax后概率接近0
        att = att.masked_fill(mask, float('-inf'))
        
        # Softmax归一化
        att = F.softmax(att, dim=-1)
        
        # 应用Dropout
        att = self.attn_dropout(att)
        
        # 步骤4：加权求和
        # (B, n_heads, T, T) @ (B, n_heads, T, head_dim) -> (B, n_heads, T, head_dim)
        y = att @ v
        
        # 步骤5：重塑回原始形状
        # (B, n_heads, T, head_dim) -> (B, T, n_heads, head_dim) -> (B, T, C)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        
        # 步骤6：输出投影
        y = self.resid_dropout(self.c_proj(y))
        
        return y


class CausalSelfAttention(nn.Module):
    """
    因果自注意力（Causal Self-Attention）
    
    这是GPT使用的注意力变体，它添加了因果掩码，
    确保模型在预测下一个token时只能看到之前的token。
    
    这个实现与MultiHeadAttention类似，但更明确地强调了因果性。
    """
    
    def __init__(self, d_model: int, n_heads: int, block_size: int, dropout: float = 0.1):
        super().__init__()
        
        assert d_model % n_heads == 0
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        
        # Q、K、V投影
        self.c_attn = nn.Linear(d_model, 3 * d_model)
        self.c_proj = nn.Linear(d_model, d_model)
        
        # 正则化
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        
        # 因果掩码：注册为buffer，不参与梯度计算
        # 这是一个下三角矩阵，用于确保位置i只能看到位置0到i-1
        self.register_buffer(
            "bias",
            torch.tril(torch.ones(block_size, block_size))
            .view(1, 1, block_size, block_size)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        参数:
            x: 输入张量 (batch_size, seq_len, d_model)
        
        返回:
            输出张量 (batch_size, seq_len, d_model)
        """
        B, T, C = x.size()
        
        # 计算Q、K、V
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.d_model, dim=2)
        
        # 多头重塑
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        
        # 注意力分数
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        
        # 应用因果掩码
        att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float('-inf'))
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)
        
        # 加权求和
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        
        # 输出投影
        y = self.resid_dropout(self.c_proj(y))
        
        return y


# 测试代码
if __name__ == "__main__":
    print("=" * 60)
    print("测试多头注意力机制")
    print("=" * 60)
    
    # 测试参数
    batch_size = 2
    seq_len = 16
    d_model = 64
    n_heads = 4
    
    # 创建注意力层
    attention = MultiHeadAttention(d_model=d_model, n_heads=n_heads, dropout=0.0)
    
    # 创建随机输入
    x = torch.randn(batch_size, seq_len, d_model)
    
    # 前向传播
    output = attention(x)
    
    print(f"输入形状: {x.shape}")
    print(f"输出形状: {output.shape}")
    print(f"参数数量: {sum(p.numel() for p in attention.parameters()):,}")
    
    print("\n" + "=" * 60)
    print("测试因果自注意力")
    print("=" * 60)
    
    causal_attn = CausalSelfAttention(
        d_model=d_model, 
        n_heads=n_heads, 
        block_size=256,
        dropout=0.0
    )
    
    output2 = causal_attn(x)
    print(f"输入形状: {x.shape}")
    print(f"输出形状: {output2.shape}")
    print(f"参数数量: {sum(p.numel() for p in causal_attn.parameters()):,}")
    
    print("\n✅ 注意力机制测试通过！")
