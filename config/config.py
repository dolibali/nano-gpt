"""
GPT模型配置文件

这里定义了模型的各种超参数配置。
你可以通过修改这些参数来调整模型的大小和行为。
"""

from dataclasses import dataclass


@dataclass
class GPTConfig:
    """
    GPT模型的配置类
    
    属性:
        vocab_size: 词表大小，即模型可以识别的不同token数量
        n_layers: Transformer Block的数量（模型深度）
        n_heads: 多头注意力中的头数
        d_model: 嵌入维度（模型的"宽度"）
        block_size: 最大序列长度（上下文窗口大小）
        dropout: Dropout比率，用于防止过拟合
    """
    
    # 词表大小（使用GPT-2的BPE分词器）
    vocab_size: int = 50257
    
    # 模型架构参数
    n_layers: int = 6      # Transformer层数
    n_heads: int = 6       # 注意力头数
    d_model: int = 384     # 嵌入维度（d_model / n_heads = 64，每个头的维度）
    block_size: int = 256  # 最大序列长度
    
    # 正则化参数
    dropout: float = 0.1
    
    def __post_init__(self):
        """验证配置参数的合法性"""
        assert self.d_model % self.n_heads == 0, \
            f"d_model ({self.d_model}) 必须能被 n_heads ({self.n_heads}) 整除"
        
        # 每个注意力头的维度
        self.head_dim = self.d_model // self.n_heads


# 预定义的配置变体

def get_nano_config() -> GPTConfig:
    """获取nano配置 - 最小版本，适合快速实验"""
    return GPTConfig(
        vocab_size=50257,
        n_layers=4,
        n_heads=4,
        d_model=256,
        block_size=128,
        dropout=0.1
    )


def get_small_config() -> GPTConfig:
    """获取small配置 - 默认配置"""
    return GPTConfig(
        vocab_size=50257,
        n_layers=6,
        n_heads=6,
        d_model=384,
        block_size=256,
        dropout=0.1
    )


def get_medium_config() -> GPTConfig:
    """获取medium配置 - 更大的模型"""
    return GPTConfig(
        vocab_size=50257,
        n_layers=8,
        n_heads=8,
        d_model=512,
        block_size=512,
        dropout=0.1
    )


# 训练配置
@dataclass
class TrainingConfig:
    """
    训练过程的配置类
    
    属性:
        batch_size: 每个批次的样本数
        learning_rate: 学习率
        max_iters: 最大训练迭代次数
        eval_interval: 每隔多少步评估一次模型
        eval_iters: 评估时计算多少个批次
        weight_decay: 权重衰减（L2正则化）
        grad_clip: 梯度裁剪阈值
    """
    
    batch_size: int = 64
    learning_rate: float = 3e-4
    max_iters: int = 5000
    eval_interval: int = 500
    eval_iters: int = 200
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    
    # 学习率调度
    warmup_iters: int = 100
    min_lr: float = 3e-5


if __name__ == "__main__":
    # 测试配置
    config = get_small_config()
    print(f"模型配置:")
    print(f"  - 层数: {config.n_layers}")
    print(f"  - 注意力头数: {config.n_heads}")
    print(f"  - 嵌入维度: {config.d_model}")
    print(f"  - 每头维度: {config.head_dim}")
    print(f"  - 序列长度: {config.block_size}")
    print(f"  - 词表大小: {config.vocab_size}")
    print(f"  - Dropout: {config.dropout}")
    
    # 估算模型参数量
    # 这是一个粗略的估计
    params_per_layer = (
        # 注意力参数: Q, K, V, O四个投影层
        4 * config.d_model * config.d_model +
        # 前馈网络参数: 两个线性层
        2 * config.d_model * (4 * config.d_model)
    )
    total_params = (
        # 词嵌入
        config.vocab_size * config.d_model +
        # 位置嵌入
        config.block_size * config.d_model +
        # Transformer层
        config.n_layers * params_per_layer +
        # 输出层（通常与词嵌入共享权重，这里单独计算）
        config.vocab_size * config.d_model
    )
    
    print(f"\n估计参数量: {total_params:,} ({total_params / 1e6:.2f}M)")
