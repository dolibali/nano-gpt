# Nano-GPT 🤖

从零开始实现一个小型GPT（Generative Pre-trained Transformer）语言模型。

## 项目简介

这是一个学习性质的项目，旨在帮助初学者深入理解Transformer架构和GPT模型的工作原理。通过亲手实现每个组件，你将掌握：

- PyTorch深度学习框架的使用
- Transformer架构的核心组件
- 自然语言处理中的分词技术
- 模型训练和文本生成的完整流程

## 项目结构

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
│   ├── attention.py         # 注意力机制
│   ├── blocks.py            # Transformer组件
│   └── utils.py             # 工具函数
├── train.py                 # 训练脚本
├── generate.py              # 生成脚本
├── notebooks/
│   └── exploration.ipynb    # 实验笔记本
└── checkpoints/             # 模型检查点
```

## 快速开始

### 1. 创建虚拟环境

```bash
# macOS/Linux
python -m venv venv
source venv/bin/activate

# Windows
python -m venv venv
venv\Scripts\activate
```

### 2. 安装依赖

**macOS (Apple Silicon):**
```bash
pip install -r requirements.txt
```

**Windows (NVIDIA GPU):**
```bash
# 先安装CUDA版本的PyTorch（访问 pytorch.org 获取最新命令）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 然后安装其他依赖
pip install -r requirements.txt
```

**Linux (NVIDIA GPU):**
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

### 3. 准备数据

```bash
python data/prepare_data.py
```

### 4. 训练模型

```bash
python train.py
```

### 5. 生成文本

```bash
python generate.py --prompt "To be, or not to be"
```

## 模型配置

默认配置（nano版本）：

| 参数 | 值 | 说明 |
|------|-----|------|
| n_layers | 6 | Transformer Block数量 |
| n_heads | 6 | 注意力头数 |
| d_model | 384 | 嵌入维度 |
| block_size | 256 | 最大序列长度 |
| dropout | 0.1 | Dropout率 |

## 学习路径

1. **阶段一**：环境搭建与PyTorch入门
2. **阶段二**：理解Transformer架构原理
3. **阶段三**：数据准备与分词器实现
4. **阶段四**：从零实现Transformer组件
5. **阶段五**：组装完整GPT模型
6. **阶段六**：实现训练流程
7. **阶段七**：文本生成与推理
8. **阶段八**：测试与优化

详细计划请查看 [plans/nano-gpt-learning-plan.md](plans/nano-gpt-learning-plan.md)

## 学习建议
先阅读 notebooks/pytorch_basics.ipynb 复习PyTorch基础
然后按顺序阅读源代码：attention.py → blocks.py → model.py
运行训练，观察损失下降
尝试调整参数，理解各组件的作用
详细的学习计划请查看 plans/nano-gpt-learning-plan.md

## 参考资料

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) - Transformer原论文
- [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) - 可视化解释
- [nanoGPT by Karpathy](https://github.com/karpathy/nanoGPT) - 参考实现

## 许可证

MIT License
