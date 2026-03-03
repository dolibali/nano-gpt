"""
Nano-GPT 文本生成脚本

这个脚本用于加载训练好的模型并生成文本。

使用方法:
    python generate.py                           # 使用默认设置
    python generate.py --prompt "To be or not"   # 指定提示文本
    python generate.py --max_tokens 500          # 生成更多token
    python generate.py --temperature 0.8         # 调整温度
    python generate.py --top_k 40                # 使用Top-K采样
"""

import os
import sys
import argparse
from pathlib import Path

import torch

# 添加项目根目录到路径
sys.path.append(str(Path(__file__).parent))

from src.model import GPT, GPTConfig
from src.tokenizer import CharacterTokenizer, BPETokenizer


def load_model(checkpoint_path: str, device: torch.device) -> tuple:
    """
    加载模型
    
    参数:
        checkpoint_path: 检查点路径
        device: 设备
    
    返回:
        (model, tokenizer, config)
    """
    print(f"加载模型: {checkpoint_path}")
    
    # 加载检查点
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # 获取模型配置
    config_dict = checkpoint['model_config']
    model_config = GPTConfig(**config_dict)
    
    # 创建模型
    model = GPT(model_config)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    print(f"模型参数数量: {sum(p.numel() for p in model.parameters()):,}")
    
    # 获取训练配置
    training_config = checkpoint.get('training_config', {})
    tokenizer_type = training_config.get('tokenizer_type', 'char')
    
    # 加载分词器
    if tokenizer_type == 'char':
        tokenizer_path = os.path.join("data/processed", "tokenizer_char.json")
        tokenizer = CharacterTokenizer.load(tokenizer_path)
    else:
        tokenizer = BPETokenizer(encoding_name="gpt2")
    
    return model, tokenizer, model_config


def generate_text(
    model: GPT,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 200,
    temperature: float = 1.0,
    top_k: int = None,
    top_p: float = None,
    device: torch.device = torch.device("cpu")
) -> str:
    """
    生成文本
    
    参数:
        model: GPT模型
        tokenizer: 分词器
        prompt: 提示文本
        max_new_tokens: 最大生成token数
        temperature: 温度参数
        top_k: Top-K采样
        top_p: Top-P采样
        device: 设备
    
    返回:
        生成的文本
    """
    # 编码提示
    if prompt:
        ids = tokenizer.encode(prompt)
    else:
        # 使用换行符作为起始token
        ids = [0]
    
    # 转换为张量
    context = torch.tensor([ids], dtype=torch.long, device=device)
    
    print(f"\n输入: {prompt}")
    print(f"输入token数: {len(ids)}")
    print(f"\n生成中...")
    print("-" * 60)
    
    # 生成
    with torch.no_grad():
        output = model.generate(
            context,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p
        )
    
    # 解码
    output_ids = output[0].tolist()
    generated_text = tokenizer.decode(output_ids)
    
    return generated_text


def interactive_mode(
    model: GPT,
    tokenizer,
    config: GPTConfig,
    device: torch.device,
    args
) -> None:
    """
    交互模式
    
    允许用户输入提示并持续生成文本。
    """
    print("\n" + "=" * 60)
    print("交互生成模式")
    print("输入提示文本，按Enter生成。输入 'quit' 退出。")
    print("=" * 60)
    
    while True:
        try:
            prompt = input("\n提示> ")
            
            if prompt.lower() in ['quit', 'exit', 'q']:
                print("再见！")
                break
            
            if not prompt.strip():
                prompt = "\n"
            
            generated = generate_text(
                model, tokenizer, prompt,
                max_new_tokens=args.max_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                device=device
            )
            
            print(generated)
            
        except KeyboardInterrupt:
            print("\n\n再见！")
            break
        except Exception as e:
            print(f"错误: {e}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="Nano-GPT 文本生成")
    
    # 模型
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/best_model.pt",
        help="模型检查点路径"
    )
    
    # 生成参数
    parser.add_argument(
        "--prompt",
        type=str,
        default="",
        help="提示文本"
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=200,
        help="最大生成token数"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8,
        help="温度参数（越高越随机）"
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=None,
        help="Top-K采样（只从概率最高的K个token中采样）"
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=None,
        help="Top-P采样（核采样）"
    )
    
    # 模式
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="交互模式"
    )
    
    # 设备
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="设备（auto/mps/cuda/cpu）"
    )
    
    args = parser.parse_args()
    
    # 设置设备
    if args.device == "auto":
        if torch.backends.mps.is_available():
            device = torch.device("mps")
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)
    
    print(f"使用设备: {device}")
    
    # 检查检查点是否存在
    if not os.path.exists(args.checkpoint):
        print(f"错误: 找不到检查点文件 {args.checkpoint}")
        print("请先运行 python train.py 训练模型")
        return
    
    # 加载模型
    model, tokenizer, config = load_model(args.checkpoint, device)
    
    # 交互模式或单次生成
    if args.interactive:
        interactive_mode(model, tokenizer, config, device, args)
    else:
        # 单次生成
        generated = generate_text(
            model, tokenizer, args.prompt,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            device=device
        )
        
        print("\n" + "=" * 60)
        print("生成结果:")
        print("=" * 60)
        print(generated)
        print("=" * 60)


if __name__ == "__main__":
    main()
