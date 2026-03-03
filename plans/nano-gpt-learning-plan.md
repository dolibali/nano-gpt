# Nano-GPT 学习计划：从零实现Transformer语言模型

## 项目概述

本项目将带你从零开始实现一个小型GPT（Generative Pre-trained Transformer）语言模型。通过这个项目，你将：

- 掌握PyTorch深度学习框架的使用
- 深入理解Transformer架构的每个组件
- 学会如何准备和处理文本数据
- 实现完整的模型训练和推理流程

## 硬件环境

- **主要开发环境**：MacBook Pro M3 Pro，24G统一内存
- **备用训练环境**：Windows笔记本，RTX 3060，6G显存

> 💡 M3 Pro的统一内存架构非常适合训练小型模型，PyTorch已支持MPS（Metal Performance Shaders）加速。

---

## 项目架构图

```mermaid
graph TB
    subgraph 数据层
        A[原始文本数据] --> B[分词器 Tokenizer]
        B --> C[词元序列 Tokens]
        C --> D[数据加载器 DataLoader]
    end
    
    subgraph 模型层
        D --> E[词嵌入层 Embedding]
        E --> F[位置编码 Positional Encoding]
        F --> G[Transformer Block 1]
        G --> H[Transformer Block 2]
        H --> I[...]
        I --> J[Transformer Block N]
        J --> K[层归一化 LayerNorm]
        K --> L[输出层 Linear]
    end
    
    subgraph 训练层
        L --> M[损失计算 Loss]
        M --> N[反向传播 Backprop]
        N --> O[优化器 Optimizer]
        O --> G
    end
    
    subgraph 推理层
        P[输入文本] --> B
        L --> Q[概率分布]
        Q --> R[采样策略]
        R --> S[生成的文本]
    end
```

---

## Transformer架构详解

```mermaid
graph TB
    subgraph GPT模型架构
        A[输入文本] --> B[Tokenization 分词]
        B --> C[Token Embeddings 词嵌入]
        B --> D[Positional Embeddings 位置嵌入]
        C --> E[嵌入相加]
        D --> E
        E --> F[Dropout]
        
        F --> G[Transformer Block]
        
        subgraph Transformer Block
            G --> H[Layer Norm 1]
            H --> I[Multi-Head Attention]
            I --> J[Residual Connection]
            G --> J
            J --> K[Layer Norm 2]
            K --> L[Feed Forward Network]
            L --> M[Residual Connection]
            J --> M
        end
        
        M --> N[... N个Block]
        N --> O[Final Layer Norm]
        O --> P[Linear 输出层]
        P --> Q[Softmax 概率分布]
    end
```

---

## 详细实施计划

### 阶段一：环境搭建与PyTorch入门

#### 1.1 项目结构创建
```
nano-gpt/
├── README.md                 # 项目说明
├── requirements.txt          # 依赖列表
├── config/
│   └── config.py            # 模型配置
├── data/
│   ├── raw/                 # 原始数据
│   ├── processed/           # 处理后的数据
│   └── prepare_data.py      # 数据准备脚本
├── src/
│   ├── __init__.py
│   ├── tokenizer.py         # 分词器
│   ├── model.py             # GPT模型
│   ├── blocks.py            # Transformer组件
│   ├── attention.py         # 注意力机制
│   └── utils.py             # 工具函数
├── train.py                 # 训练脚本
├── generate.py              # 生成脚本
├── notebooks/
│   └── exploration.ipynb    # 实验笔记本
└── checkpoints/             # 模型检查点
```

#### 1.2 环境配置
- 创建Python虚拟环境
- 安装PyTorch（支持MPS加速）
- 安装其他依赖：numpy, matplotlib, tqdm, tiktoken等

#### 1.3 PyTorch基础学习
- 张量（Tensor）操作
- 自动求导（Autograd）
- 神经网络模块（nn.Module）
- 数据加载器（DataLoader）

---

### 阶段二：理解Transformer架构原理

#### 2.1 核心概念学习
- **注意力机制**：Query、Key、Value的概念
- **多头注意力**：并行计算多个注意力头
- **位置编码**：让模型理解序列顺序
- **层归一化**：稳定训练过程
- **前馈网络**：增加模型表达能力
- **残差连接**：解决梯度消失问题

#### 2.2 数学基础复习
- 矩阵乘法与线性变换
- Softmax函数
- 概率分布与采样
- 梯度下降与反向传播

---

### 阶段三：数据准备与分词器实现

#### 3.1 数据集选择
推荐从简单到复杂：
1. **莎士比亚文本**：约1MB，适合快速实验
2. **Tiny Shakespeare**：更小的子集
3. **中文数据集**：如红楼梦、西游记等古典文学

#### 3.2 分词器实现
- **字符级分词器**：最简单，适合入门
- **BPE分词器**：使用tiktoken库实现
- **词表构建**：建立token到ID的映射

#### 3.3 数据处理
- 文本清洗与预处理
- 序列切分与滑动窗口
- 批量数据生成

---

### 阶段四：从零实现Transformer组件

#### 4.1 注意力机制（attention.py）
```python
# 核心组件预览
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        # 初始化Q、K、V投影层
        pass
    
    def forward(self, x, mask=None):
        # 计算注意力分数
        # 应用mask（因果注意力）
        # 返回加权输出
        pass
```

#### 4.2 前馈网络（blocks.py）
```python
class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff):
        # 两层线性变换 + GELU激活
        pass
```

#### 4.3 Transformer Block（blocks.py）
```python
class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff):
        # 组合注意力和前馈网络
        # 添加层归一化和残差连接
        pass
```

---

### 阶段五：组装完整GPT模型

#### 5.1 模型架构（model.py）
```python
class GPT(nn.Module):
    def __init__(self, config):
        # 词嵌入层
        # 位置嵌入层
        # N个Transformer Block
        # 输出层
        pass
    
    def forward(self, idx):
        # 前向传播
        pass
```

#### 5.2 模型配置
```python
@dataclass
class GPTConfig:
    vocab_size: int = 50257    # 词表大小
    n_layers: int = 6          # 层数
    n_heads: int = 6           # 注意力头数
    d_model: int = 384         # 嵌入维度
    block_size: int = 256      # 最大序列长度
    dropout: float = 0.1       # Dropout率
```

---

### 阶段六：实现训练流程

#### 6.1 训练脚本（train.py）
- 数据加载
- 模型初始化
- 损失函数：交叉熵损失
- 优化器：AdamW
- 学习率调度：余弦退火
- 训练循环与验证
- 检查点保存

#### 6.2 训练技巧
- 梯度裁剪
- 混合精度训练（可选）
- 定期评估与日志记录

---

### 阶段七：文本生成与推理

#### 7.1 生成脚本（generate.py）
- 模型加载
- 文本编码
- 自回归生成
- 文本解码

#### 7.2 采样策略
- **贪婪搜索**：选择概率最高的token
- **温度采样**：控制生成多样性
- **Top-K采样**：限制候选token数量
- **Top-P采样**：核采样

---

### 阶段八：测试与优化

#### 8.1 模型评估
- 计算困惑度（Perplexity）
- 生成质量评估
- 训练曲线分析

#### 08.2 优化方向
- 增大数据规模
- 调整模型配置
- 尝试不同的分词策略
- 实现更高效的训练技巧

---

## 学习资源推荐

### 论文
1. [Attention Is All You Need](https://arxiv.org/abs/1706.03762) - Transformer原论文
2. [GPT-1 Paper](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf)
3. [GPT-2 Paper](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)

### 教程与博客
1. [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) - 可视化解释
2. [Andrej Karpathy的nanoGPT](https://github.com/karpathy/nanoGPT) - 参考实现
3. [PyTorch官方教程](https://pytorch.org/tutorials/)

### 视频
1. [Andrej Karpathy: Let's build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY)
2. [李宏毅机器学习课程](https://www.youtube.com/c/HungyiLeeNTU)

---

## 预期成果

完成本项目后，你将拥有：

1. ✅ 一个可运行的nano-GPT模型
2. ✅ 对Transformer架构的深入理解
3. ✅ PyTorch深度学习框架的实践经验
4. ✅ 可扩展的代码基础，可以继续改进

---

## 开始行动

准备好开始了吗？让我们从**阶段一：环境搭建**开始！
