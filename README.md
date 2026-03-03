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
# 使用默认配置训练
python train.py

# 指定配置和迭代次数
python train.py --config small --max_iters 5000

# 从检查点恢复训练
python train.py --resume checkpoints/checkpoint_1000.pt

# 使用BPE分词器（推荐中文）
python train.py --tokenizer bpe --max_iters 5000

# 减少批次大小以节省内存
python train.py --batch_size 16 --max_iters 5000
```

#### 训练参数说明：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--config` | `small` | 模型配置：`nano`, `small`, `medium` |
| `--batch_size` | `32` | 批次大小（内存不足时减小） |
| `--max_iters` | `5000` | 最大训练迭代次数 |
| `--learning_rate` | `3e-4` | 学习率 |
| `--eval_interval` | `500` | 评估间隔 |
| `--tokenizer` | `char` | 分词器类型：`char`, `bpe` |
| `--resume` | `None` | 恢复训练的检查点路径 |
| `--device` | `auto` | 设备：`auto`, `mps`, `cuda`, `cpu` |
| `--seed` | `42` | 随机种子 |

#### 模型配置对比：

| 配置 | 层数 | 头数 | 嵌入维度 | 参数量 | 内存需求 |
|------|------|------|----------|--------|----------|
| `nano` | 4 | 4 | 256 | ~5M | 低 (~4GB) |
| `small` | 6 | 6 | 384 | ~15M | 中 (~8GB) |
| `medium` | 8 | 8 | 512 | ~40M | 高 (~16GB) |

#### 内存不足解决方案：

```bash
# 方案1：使用更小的配置
python train.py --config nano --tokenizer bpe

# 方案2：减少批次大小
python train.py --batch_size 16

# 方案3：使用字符级分词器（词表小）
python train.py --tokenizer char

# 方案4：设置MPS内存限制（macOS）
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0
python train.py --batch_size 16
```

### 5. 推理/生成文本

训练完成后，使用 `generate.py` 进行文本生成：

```bash
# 基本生成（使用最佳模型）
python generate.py --prompt "To be, or not to be"

# 指定检查点
python generate.py --checkpoint checkpoints/checkpoint_5000.pt --prompt "ROMEO:"

# 调整生成参数
python generate.py --prompt "ROMEO:" --max_tokens 500 --temperature 0.8

# 使用Top-K采样
python generate.py --prompt "ROMEO:" --top_k 40

# 使用Top-P（核）采样
python generate.py --prompt "ROMEO:" --top_p 0.9

# 交互模式（持续对话）
python generate.py --interactive
```

#### 生成参数说明：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--checkpoint` | `checkpoints/best_model.pt` | 模型检查点路径 |
| `--prompt` | `""` | 输入提示文本 |
| `--max_tokens` | `200` | 最大生成token数 |
| `--temperature` | `0.8` | 温度参数（越高越随机，越低越确定） |
| `--top_k` | `None` | Top-K采样（只从概率最高的K个token中采样） |
| `--top_p` | `None` | Top-P采样（核采样，累积概率达到P时停止） |
| `--interactive` | `False` | 交互模式 |
| `--device` | `auto` | 计算设备 |

#### 采样策略说明：

- **Temperature（温度）**:
  - `temperature = 1.0`: 正常采样
  - `temperature < 1.0`: 更确定，倾向于高概率token
  - `temperature > 1.0`: 更随机，增加多样性
  - `temperature → 0`: 接近贪婪搜索

- **Top-K采样**: 只从概率最高的K个token中采样，避免低概率token
- **Top-P采样**: 从累积概率达到P的最小token集合中采样

## 模型配置

默认配置（small版本）：

| 参数 | 值 | 说明 |
|------|-----|------|
| n_layers | 6 | Transformer Block数量 |
| n_heads | 6 | 注意力头数 |
| d_model | 384 | 嵌入维度 |
| block_size | 256 | 最大序列长度 |
| dropout | 0.1 | Dropout率 |

## 训练中文语料

### 1. 准备中文数据

将你的中文文本文件（如 `.txt`）放到项目中，然后运行：

```bash
# 使用自定义中文文本文件
python data/prepare_data.py --input /path/to/your/chinese.txt --name chinese

# 示例：使用红楼梦文本
python data/prepare_data.py --input data/raw/hongloumeng.txt --name hongloumeng
```

### 2. 训练中文模型

**重要：中文训练推荐使用BPE分词器**

```bash
# 使用BPE分词器训练（推荐中文）
python train.py --tokenizer bpe --max_iters 10000

# 使用更大的模型（中文语料通常较大）
python train.py --config medium --tokenizer bpe --max_iters 20000
```

### 3. 生成中文文本

```bash
# 生成中文文本
python generate.py --prompt "红楼梦" --max_tokens 500 --temperature 0.8
```

### 中文训练建议

| 建议 | 说明 |
|------|------|
| 分词器 | 推荐使用BPE（`--tokenizer bpe`） |
| 语料大小 | 中文语料建议至少10MB以上 |
| 模型大小 | 中文建议使用medium或更大配置 |
| 训练迭代 | 中文语料建议10000次迭代以上 |

### 常见中文语料来源

- **古典文学**: 红楼梦、三国演义、西游记等（公有领域）
- **维基百科**: 中文维基百科dump
- **新闻数据**: 公开新闻数据集
- **小说语料**: 网络公开小说（注意版权）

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
