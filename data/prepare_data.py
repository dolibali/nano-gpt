"""
数据准备脚本

这个脚本用于下载和处理训练数据。

我们将使用莎士比亚文本作为示例数据集：
- 小型：约1MB，适合快速实验
- 英文文本，适合学习
- 公有领域，无版权问题

数据准备流程：
1. 下载原始数据
2. 文本清洗
3. 分词
4. 划分训练/验证集
5. 保存处理后的数据
"""

import os
import sys
import urllib.request
import json
from pathlib import Path

import numpy as np

# 添加项目根目录到路径
sys.path.append(str(Path(__file__).parent.parent))

from src.tokenizer import CharacterTokenizer, BPETokenizer


def download_shakespeare(data_dir: str) -> str:
    """
    下载莎士比亚文本数据集
    
    参数:
        data_dir: 数据目录
    
    返回:
        文件路径
    """
    url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    
    raw_dir = os.path.join(data_dir, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    
    filepath = os.path.join(raw_dir, "shakespeare.txt")
    
    if os.path.exists(filepath):
        print(f"文件已存在: {filepath}")
        return filepath
    
    print(f"正在下载莎士比亚数据集...")
    print(f"URL: {url}")
    
    try:
        urllib.request.urlretrieve(url, filepath)
        print(f"下载完成: {filepath}")
    except Exception as e:
        print(f"下载失败: {e}")
        print("请手动下载数据集并保存到 data/raw/shakespeare.txt")
        raise
    
    return filepath


def load_text(filepath: str) -> str:
    """
    加载文本文件
    
    参数:
        filepath: 文件路径
    
    返回:
        文本内容
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        return f.read()


def prepare_char_tokenizer_data(
    text: str,
    output_dir: str,
    train_ratio: float = 0.9
) -> dict:
    """
    使用字符级分词器准备数据
    
    参数:
        text: 原始文本
        output_dir: 输出目录
        train_ratio: 训练集比例
    
    返回:
        元信息字典
    """
    print("\n使用字符级分词器...")
    
    # 创建并训练分词器
    tokenizer = CharacterTokenizer()
    tokenizer.train(text)
    
    # 编码文本
    print("编码文本...")
    ids = tokenizer.encode(text)
    ids = np.array(ids, dtype=np.uint16)
    
    # 划分数据集
    split_idx = int(len(ids) * train_ratio)
    train_ids = ids[:split_idx]
    val_ids = ids[split_idx:]
    
    print(f"训练集大小: {len(train_ids):,} tokens")
    print(f"验证集大小: {len(val_ids):,} tokens")
    print(f"词表大小: {tokenizer.vocab_size}")
    
    # 保存数据
    processed_dir = os.path.join(output_dir, "processed")
    os.makedirs(processed_dir, exist_ok=True)
    
    train_path = os.path.join(processed_dir, "train_char.bin")
    val_path = os.path.join(processed_dir, "val_char.bin")
    
    train_ids.tofile(train_path)
    val_ids.tofile(val_path)
    
    print(f"训练数据已保存: {train_path}")
    print(f"验证数据已保存: {val_path}")
    
    # 保存分词器
    tokenizer_path = os.path.join(processed_dir, "tokenizer_char.json")
    tokenizer.save(tokenizer_path)
    print(f"分词器已保存: {tokenizer_path}")
    
    return {
        "tokenizer_type": "char",
        "vocab_size": tokenizer.vocab_size,
        "train_size": len(train_ids),
        "val_size": len(val_ids),
        "train_path": train_path,
        "val_path": val_path,
        "tokenizer_path": tokenizer_path
    }


def prepare_bpe_tokenizer_data(
    text: str,
    output_dir: str,
    train_ratio: float = 0.9
) -> dict:
    """
    使用BPE分词器准备数据
    
    参数:
        text: 原始文本
        output_dir: 输出目录
        train_ratio: 训练集比例
    
    返回:
        元信息字典
    """
    print("\n使用BPE分词器...")
    
    # 创建分词器
    tokenizer = BPETokenizer(encoding_name="gpt2")
    
    # 编码文本
    print("编码文本...")
    ids = tokenizer.encode(text)
    ids = np.array(ids, dtype=np.uint16)
    
    # 划分数据集
    split_idx = int(len(ids) * train_ratio)
    train_ids = ids[:split_idx]
    val_ids = ids[split_idx:]
    
    print(f"训练集大小: {len(train_ids):,} tokens")
    print(f"验证集大小: {len(val_ids):,} tokens")
    print(f"词表大小: {tokenizer.vocab_size}")
    
    # 保存数据
    processed_dir = os.path.join(output_dir, "processed")
    os.makedirs(processed_dir, exist_ok=True)
    
    train_path = os.path.join(processed_dir, "train_bpe.bin")
    val_path = os.path.join(processed_dir, "val_bpe.bin")
    
    train_ids.tofile(train_path)
    val_ids.tofile(val_path)
    
    print(f"训练数据已保存: {train_path}")
    print(f"验证数据已保存: {val_path}")
    
    return {
        "tokenizer_type": "bpe",
        "vocab_size": tokenizer.vocab_size,
        "train_size": len(train_ids),
        "val_size": len(val_ids),
        "train_path": train_path,
        "val_path": val_path,
        "encoding_name": "gpt2"
    }


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Nano-GPT 数据准备")
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="输入文本文件路径（如果不指定，则下载莎士比亚数据集）"
    )
    parser.add_argument(
        "--name",
        type=str,
        default="custom",
        help="数据集名称（用于保存文件）"
    )
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("Nano-GPT 数据准备")
    print("=" * 60)
    
    # 数据目录
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = script_dir  # data文件夹
    
    # 加载数据
    if args.input:
        # 使用自定义文本文件
        filepath = args.input
        print(f"\n使用自定义数据: {filepath}")
        
        if not os.path.exists(filepath):
            print(f"错误: 文件不存在 {filepath}")
            return
        
        text = load_text(filepath)
    else:
        # 下载莎士比亚数据集
        filepath = download_shakespeare(data_dir)
        text = load_text(filepath)
    
    print(f"\n文本长度: {len(text):,} 字符")
    print(f"前100个字符: {text[:100]}...")
    
    # 准备两种分词器的数据
    meta = {}
    
    # 字符级分词器（推荐入门使用）
    meta["char"] = prepare_char_tokenizer_data(text, data_dir)
    
    # BPE分词器（更高效，支持中文）
    meta["bpe"] = prepare_bpe_tokenizer_data(text, data_dir)
    
    # 保存元信息
    meta_path = os.path.join(data_dir, "processed", "meta.json")
    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2)
    print(f"\n元信息已保存: {meta_path}")
    
    print("\n" + "=" * 60)
    print("数据准备完成！")
    print("=" * 60)
    
    print("\n下一步:")
    print("1. 运行 python train.py 开始训练")
    print("2. 或修改 train.py 中的配置来调整模型参数")
    
    if args.input:
        print(f"\n提示: 使用了自定义数据集 '{args.name}'")
        print("训练时请确保使用正确的分词器类型（推荐中文使用BPE）")


if __name__ == "__main__":
    main()
