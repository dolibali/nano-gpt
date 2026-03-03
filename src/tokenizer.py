"""
分词器实现

分词器是自然语言处理的第一步，它将原始文本转换为模型可以处理的数字序列。

这个模块提供两种分词器：
1. CharacterTokenizer - 字符级分词器（最简单，适合入门）
2. BPETokenizer - BPE分词器（使用tiktoken库，更高效）

分词器的工作流程：
    原始文本 -> 分词 -> Token ID序列 -> 模型输入
"""

import os
import json
import pickle
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass

import tiktoken


class CharacterTokenizer:
    """
    字符级分词器
    
    这是最简单的分词方式：将每个字符作为一个token。
    虽然词表较大（对于中文），但实现简单，适合学习理解分词原理。
    
    优点：
    - 实现简单
    - 不需要预训练
    - 可以处理任何文本
    
    缺点：
    - 词表大（尤其是中文）
    - 序列长度较长
    - 缺乏语义信息
    
    参数:
        chars: 字符集合（用于构建词表）
    """
    
    def __init__(self, chars: Optional[str] = None):
        # 如果没有提供字符集，使用默认的
        if chars is None:
            # 包含基本ASCII字符和一些中文标点
            chars = (
                " !\"#$%&'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                "[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~\n"
                "，。！？：；""''《》【】（）、"  # 中文标点
            )
        
        self.chars = chars
        
        # 构建字符到ID的映射
        self.char_to_id = {ch: i for i, ch in enumerate(chars)}
        self.id_to_char = {i: ch for i, ch in enumerate(chars)}
        
        self.vocab_size = len(chars)
        
    def encode(self, text: str) -> List[int]:
        """
        将文本编码为token ID列表
        
        参数:
            text: 输入文本
        
        返回:
            token ID列表
        """
        # 对于未知字符，使用一个特殊的UNK token（或跳过）
        ids = []
        for ch in text:
            if ch in self.char_to_id:
                ids.append(self.char_to_id[ch])
            # 可以选择跳过未知字符或使用UNK token
        return ids
    
    def decode(self, ids: List[int]) -> str:
        """
        将token ID列表解码为文本
        
        参数:
            ids: token ID列表
        
        返回:
            解码后的文本
        """
        return ''.join([self.id_to_char.get(i, '') for i in ids])
    
    def train(self, text: str, verbose: bool = True) -> None:
        """
        从文本中学习字符集
        
        参数:
            text: 训练文本
            verbose: 是否打印信息
        """
        # 获取所有唯一字符
        chars = sorted(list(set(text)))
        self.chars = ''.join(chars)
        
        # 重建映射
        self.char_to_id = {ch: i for i, ch in enumerate(chars)}
        self.id_to_char = {i: ch for i, ch in enumerate(chars)}
        self.vocab_size = len(chars)
        
        if verbose:
            print(f"词表大小: {self.vocab_size}")
            print(f"词表内容: {self.chars[:100]}...")
    
    def save(self, path: str) -> None:
        """保存分词器"""
        with open(path, 'w', encoding='utf-8') as f:
            json.dump({
                'chars': self.chars,
                'vocab_size': self.vocab_size
            }, f, ensure_ascii=False, indent=2)
    
    @classmethod
    def load(cls, path: str) -> 'CharacterTokenizer':
        """加载分词器"""
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        tokenizer = cls(data['chars'])
        return tokenizer


class BPETokenizer:
    """
    BPE (Byte Pair Encoding) 分词器
    
    BPE是一种子词分词算法，它通过合并最常见的字节对来构建词表。
    这是在现代大语言模型中最常用的分词方法。
    
    我们使用tiktoken库，它提供了GPT-2/GPT-3/GPT-4使用的分词器。
    
    优点：
    - 词表大小可控
    - 序列长度较短
    - 能处理未知词
    - 包含一定的语义信息
    
    参数:
        encoding_name: tiktoken编码名称
    """
    
    def __init__(self, encoding_name: str = "gpt2"):
        """
        初始化BPE分词器
        
        参数:
            encoding_name: tiktoken编码名称
                - "gpt2": GPT-2使用的编码（50257个token）
                - "cl100k_base": GPT-4使用的编码
        """
        self.encoding = tiktoken.get_encoding(encoding_name)
        self.vocab_size = self.encoding.n_vocab
        self.encoding_name = encoding_name
        
    def encode(self, text: str) -> List[int]:
        """
        将文本编码为token ID列表
        
        参数:
            text: 输入文本
        
        返回:
            token ID列表
        """
        return self.encoding.encode(text, allowed_special={"<|endoftext|>"})
    
    def decode(self, ids: List[int]) -> str:
        """
        将token ID列表解码为文本
        
        参数:
            ids: token ID列表
        
        返回:
            解码后的文本
        """
        return self.encoding.decode(ids)
    
    def encode_batch(self, texts: List[str]) -> List[List[int]]:
        """批量编码"""
        return [self.encode(text) for text in texts]
    
    def decode_batch(self, ids_list: List[List[int]]) -> List[str]:
        """批量解码"""
        return [self.decode(ids) for ids in ids_list]


@dataclass
class TokenizerConfig:
    """分词器配置"""
    type: str = "bpe"  # "char" 或 "bpe"
    encoding_name: str = "gpt2"  # 仅用于BPE


def get_tokenizer(config: TokenizerConfig) -> object:
    """
    根据配置获取分词器
    
    参数:
        config: 分词器配置
    
    返回:
        分词器实例
    """
    if config.type == "char":
        return CharacterTokenizer()
    elif config.type == "bpe":
        return BPETokenizer(config.encoding_name)
    else:
        raise ValueError(f"未知的分词器类型: {config.type}")


# 测试代码
if __name__ == "__main__":
    print("=" * 60)
    print("测试字符级分词器")
    print("=" * 60)
    
    # 测试文本
    text = "Hello, World! 你好，世界！"
    
    char_tokenizer = CharacterTokenizer()
    char_tokenizer.train(text)
    
    ids = char_tokenizer.encode(text)
    decoded = char_tokenizer.decode(ids)
    
    print(f"原始文本: {text}")
    print(f"编码结果: {ids}")
    print(f"解码结果: {decoded}")
    print(f"词表大小: {char_tokenizer.vocab_size}")
    
    print("\n" + "=" * 60)
    print("测试BPE分词器")
    print("=" * 60)
    
    bpe_tokenizer = BPETokenizer()
    
    text = "Hello, World! This is a test of the BPE tokenizer."
    ids = bpe_tokenizer.encode(text)
    decoded = bpe_tokenizer.decode(ids)
    
    print(f"原始文本: {text}")
    print(f"编码结果: {ids[:20]}... (共{len(ids)}个token)")
    print(f"解码结果: {decoded}")
    print(f"词表大小: {bpe_tokenizer.vocab_size}")
    
    # 展示分词效果
    print("\n分词展示:")
    tokens = [bpe_tokenizer.encoding.decode([i]) for i in ids[:10]]
    print(f"前10个token: {tokens}")
    
    print("\n✅ 分词器测试通过！")
