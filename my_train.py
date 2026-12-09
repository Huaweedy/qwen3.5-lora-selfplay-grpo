"""手写闯关版：Qwen3.5-4B 角色“心口不一”风格 LoRA / QLoRA 训练器。

闯关路线（共 5 个核心函数，从上到下逐关攻克）：
  第 1 关：preprocess_one   -> Chat Template + 关思考模式 + 提问区 -100 Loss Mask（支持本地免GPU自测！）
  第 2 关：load_base_model  -> 半精度 fp16 与 4bit NF4 QLoRA 加载
  第 3 关：attach_lora      -> k-bit 预处理 + LoraConfig + get_peft_model
  第 4 关：build_trainer    -> TrainingArguments + DataCollatorForSeq2Seq + Trainer
  第 5 关：train_and_save   -> 启动训练 + 统计峰值显存/耗时 + save_pretrained

本地测试第 1 关命令（无需 GPU / 无需下载大模型）：
  python my_train.py --test_step1
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

# 角色统一轻量 System Prompt（与推理脚本保持 100% 一致）
ROLE_SYSTEM_PROMPTS = {
    "role_a": (
        "你是轻小说《双主角日常轻小说》中的主角角色A，正在和B同学对话。"
        "请用原著心口不一的风格回应：先用括号（）写一句简短的第一人称内心OS或微动作，再用直角引号「」写你说出口的台词。"
    ),
    "role_b": (
        "你是轻小说《双主角日常轻小说》中的主角角色B，正在和角色A对话。"
        "请用原著心口不一的风格回应：先用括号（）写一句简短的第一人称内心OS或微动作，再用直角引号「」写你说出口的台词。"
    ),
}


# ============================================================================
# 🎯 第 1 关：手写单条样本预处理（Chat Template + 关思考 + -100 Loss Mask）
# ============================================================================
def preprocess_one(example: dict, tokenizer, system_prompt: str, max_length: int) -> dict:
    MAX_LENGTH = max_length

    # 1. 合并指令和可选输入
    user_content = example["instruction"]
    if example.get("input"):
        user_content = f"{user_content}\n{example['input']}"

    # 2. 用 Qwen3.5 原生对话模板生成“提问前缀”（不再手写 Human/Assistant！）
    prompt_text = tokenizer.apply_chat_template(
      [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_content}],
      tokenize=False,
      add_generation_prompt=True,  # 自动拼 assistant 开头
      enable_thinking=False,       # 关键！关掉 Qwen3.5 默认 <think> 思考块，直接输出回答
    )
    # 3. 回答末尾拼上原生结束符 eos_token（如 <|im_end|>），教模型答完就刹车
    response_text = example["output"] + tokenizer.eos_token

    # 4. 分别分词，避免中间插入多余特殊符号
    instruction = tokenizer(prompt_text, add_special_tokens=False)
    response = tokenizer(response_text, add_special_tokens=False)

    # 5. 拼接输入与 Loss Mask（提问区全填 -100，只对回答算 loss）
    input_ids = instruction["input_ids"] + response["input_ids"]
    attention_mask = [1] * len(input_ids)
    labels = [-100] * len(instruction["input_ids"]) + response["input_ids"]

    # 6. 超长同步截断，保持三者等长
    if len(input_ids) > MAX_LENGTH:
        input_ids = input_ids[:MAX_LENGTH]
        attention_mask = attention_mask[:MAX_LENGTH]
        labels = labels[:MAX_LENGTH]

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }
    """将单条 {"instruction": ..., "output": ...} 转换成模型训练所需的 3 个字段。

    你需要完成的 4 个步骤：
    1. 构造 messages（含 system 和 user 两条消息），调用 tokenizer.apply_chat_template(...)
       生成提问前缀字符串 prompt_text：
       - 注意传 tokenize=False
       - 注意传 add_generation_prompt=True（自动拼好 assistant 开头标记）
       - 注意传 enable_thinking=False（关掉 Qwen3.5 默认的 <think> 思考块！）
    2. 构造回答文本 answer_text = example["output"] + tokenizer.eos_token
       （为什么一定要拼 eos_token？为了教模型说完台词就刹车！）
    3. 分别用 tokenizer(..., add_special_tokens=False)["input_ids"] 把
       prompt_text 转成 prompt_ids，把 answer_text 转成 answer_ids。
    4. 拼接并按 max_length 截断，返回字典：
       - "input_ids"     : (prompt_ids + answer_ids)[:max_length]
       - "attention_mask": 全为 1，长度与 input_ids 相同
       - "labels"        : 提问区全填 -100，回答区填 answer_ids，同样按 max_length 截断
    """

# ============================================================================
# 🎯 第 2 关：加载基座模型（半精度 fp16 vs 4bit NF4 QLoRA）
# ============================================================================
def load_base_model(model_name: str, mode: str):
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    # 把 4-bit 量化参数统一放进 BitsAndBytesConfig（新版 transformers 必填方式）
    bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,                       # 开启 4-bit 量化（注意每行末尾都有逗号）
    # 自动检测显卡是否原生支持 bf16（L4/A100 用 bf16，T4 自动切 fp16）
    bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    bnb_4bit_use_double_quant=True,          # 开启双重量化，进一步省显存
    bnb_4bit_quant_type="nf4",               # QLoRA 标配 NF4 量化类型
    )
    if mode == "qlora4bit":
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            low_cpu_mem_usage=True,
            device_map={"": 0},
        )
    elif mode == "fp16":
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
            device_map="auto",
        )
    return model
    """按 mode ('fp16' 或 'qlora4bit') 加载 Qwen3.5-4B 基座模型。

    提示（过第 1 关后我们再来细讲并写这一关）：
    - mode == "qlora4bit" 时配置 BitsAndBytesConfig（4bit + nf4 + double_quant + fp16 计算）
    - mode == "fp16" 时直接 torch_dtype=torch.float16, device_map="auto"
    """


# ============================================================================
# 🎯 第 3 关：挂载 LoRA 适配器
# ============================================================================
def attach_lora(model, mode: str, r: int):
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
    config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    target_modules="all-linear",  # 只挂核心注意力层，大幅减少 LoRA 优化器显存
    r=r,
    lora_alpha=r * 2,
    lora_dropout=0.05,
    bias="none",
    )
    if mode == "qlora4bit":
        model = prepare_model_for_kbit_training(model)  # 4bit 训练必调，防止梯度断链
    else:
        model.enable_input_require_grads()              # fp16 开梯度检查点必调
    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    return model
    """准备梯度 + 配置 LoraConfig + get_peft_model + 打印可训练参数比例。"""


# ============================================================================
# 🎯 第 4 关：配置 TrainingArguments 与 Trainer
# ============================================================================
def build_trainer(model, tokenizer, tokenized_ds, output_dir: Path, epochs: int, lr: float):
    from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments
    args = TrainingArguments(
    output_dir=str(output_dir),
    per_device_train_batch_size=2,   # T4 跑 4B 先设 1 防 OOM，显存够再试 2
    gradient_accumulation_steps=4,  # 配合梯度累积，保持等效 batch_size=16
    learning_rate=lr,
    save_strategy="epoch",
    save_total_limit=2,
    logging_steps=10,
    num_train_epochs=epochs,
    gradient_checkpointing=True,     # 开梯度检查点大幅省显存
    fp16=True,                       # T4 用 fp16 混合精度训练（不再需要 adam_epsilon=1e-4）
    report_to="none",
    )
    trainer = Trainer(
    model=model,
    args=args,
    processing_class=tokenizer,
    train_dataset=tokenized_ds,
    data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True),
    )  
    return trainer
    """组装 TrainingArguments、DataCollatorForSeq2Seq 和 Trainer。"""


# ============================================================================
# 🎯 第 5 关：启动训练、记录峰值显存/耗时并保存 LoRA 权重
# ============================================================================
def train_and_save(trainer, model, tokenizer, output_dir: Path) -> dict:
    import torch

    # 1. 训练前清零历史峰值显存记录 + 记下开始时间
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    start_ts = time.time()

    # 2. 正式训练，拿返回值（里面有平均 training_loss）
    train_result = trainer.train()

    # 3. 计算耗时(秒) + 读取峰值显存并除以 1024**3 换算成 GB
    elapsed_sec = round(time.time() - start_ts, 1)
    peak_mem_gb = (
        round(torch.cuda.max_memory_allocated() / (1024**3), 2)
        if torch.cuda.is_available()
        else 0.0
    )

    # 4. 保存 LoRA 适配器（只存几十MB增量）+ 把统计结果写进 train_stats.json
    adapter_dir = output_dir / "final_adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    stats = {
        "train_loss": round(float(train_result.training_loss), 4),
        "elapsed_sec": elapsed_sec,
        "peak_mem_gb": peak_mem_gb,
    }
    (output_dir / "train_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return stats


# ============================================================================
# 🧪 本地免 GPU 单元测试（专门用于立刻验证你的第 1 关写得对不对）
# ============================================================================
class _MockQwenTokenizer:
    """轻量假分词器：模拟 Qwen3.5 的 apply_chat_template 与分词行为（按字符转成数字 ID）。"""

    eos_token = "<|im_end|>"

    def __init__(self) -> None:
        self.called_enable_thinking = None
        self.called_add_gen_prompt = None

    def apply_chat_template(
        self,
        messages: list[dict],
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        enable_thinking: bool = True,
    ) -> str:
        assert tokenize is False, "apply_chat_template 请传 tokenize=False！"
        self.called_add_gen_prompt = add_generation_prompt
        self.called_enable_thinking = enable_thinking
        # 模拟 Qwen ChatML 拼接格式
        parts = [f"<|{m['role']}|>{m['content']}<|im_end|>" for m in messages]
        if add_generation_prompt:
            parts.append("<|assistant|>")
        return "".join(parts)

    def __call__(self, text: str, add_special_tokens: bool = True) -> dict[str, list[int]]:
        assert add_special_tokens is False, "二次分词请传 add_special_tokens=False，避免重复加特殊符号！"
        # 简单用每个字符的 Unicode 码点作为 token id
        return {"input_ids": [ord(ch) for ch in text]}


def _run_step1_self_test() -> None:
    """用真实角色A样本验证第 1 关 preprocess_one 的全部关键细节。"""
    tok = _MockQwenTokenizer()
    sample = {
        "instruction": "我没有在想什么色色的事情喔。",
        "output": "（就算她笑咪咪地说，我还是无法相信。）「绝对是骗人的。」",
    }
    sys_prompt = ROLE_SYSTEM_PROMPTS["role_a"]

    # 1. 常规长度测试
    out = preprocess_one(sample, tok, sys_prompt, max_length=384)
    assert tok.called_add_gen_prompt is True, "❌ 漏传了 add_generation_prompt=True！"
    assert tok.called_enable_thinking is False, "❌ 漏传了 enable_thinking=False（Qwen3.5 会默认进思考模式）！"
    assert set(out.keys()) >= {"input_ids", "attention_mask", "labels"}, "❌ 返回字典必须包含 input_ids, attention_mask, labels！"

    ids, mask, labels = out["input_ids"], out["attention_mask"], out["labels"]
    assert len(ids) == len(mask) == len(labels), "❌ 三个列表长度必须完全一致！"
    assert all(x == 1 for x in mask), "❌ attention_mask 应该全为 1！"

    # 检查提问区是否被正确屏蔽为 -100，回答区是否保留原 ID 且以 eos_token 结尾
    ans_len = len(sample["output"] + tok.eos_token)
    prompt_len = len(ids) - ans_len
    assert prompt_len > 0, "❌ prompt_ids 长度异常，请检查拼接逻辑！"
    assert all(x == -100 for x in labels[:prompt_len]), "❌ 提问区的 labels 没有全部设为 -100！"
    assert labels[prompt_len:] == ids[prompt_len:], "❌ 回答区的 labels 应该与回答区的 input_ids 一致！"

    # 2. 截断测试（max_length 很小时不能越界）
    short_out = preprocess_one(sample, tok, sys_prompt, max_length=20)
    assert len(short_out["input_ids"]) == 20 and len(short_out["labels"]) == 20, "❌ 没有按 max_length 正确截断！"

    print("🎉 第 1 关全绿通关！！Chat Template、关思考、eos 刹车、-100 Loss Mask 和截断全部 100% 正确！")


# ============================================================================
# 🚀 主入口（5 关全部写完后，可直接放到 Colab Pro 上正式开训！）
# ============================================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="我的手写 Qwen3.5-4B 角色微调训练器")
    parser.add_argument("--test_step1", action="store_true", help="本地免 GPU 测试第 1 关")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen3.5-4B")
    parser.add_argument("--role", choices=["role_a", "role_b"], default="role_a")
    parser.add_argument("--train_file", type=str, default="data/role_a_train.jsonl")
    parser.add_argument("--output_dir", type=str, default="./outputs/my_role_a_lora")
    parser.add_argument("--mode", choices=["fp16", "qlora4bit"], default="fp16")
    parser.add_argument("--r", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max_length", type=int, default=384)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.test_step1:
        _run_step1_self_test()
        return

    # 延迟导入重型深度学习库，保证本地 --test_step1 秒跑不卡顿
    from datasets import load_dataset
    from transformers import AutoTokenizer

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    system_prompt = ROLE_SYSTEM_PROMPTS[args.role]

    # 1. 分词器 + 第 1 关预处理
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    raw_ds = load_dataset("json", data_files=args.train_file, split="train")
    tokenized_ds = raw_ds.map(
        lambda ex: preprocess_one(ex, tokenizer, system_prompt, args.max_length),
        remove_columns=raw_ds.column_names,
    )

    # 2. 第 2 关：加载基座模型
    model = load_base_model(args.model_name, args.mode)

    # 3. 第 3 关：挂载 LoRA
    model = attach_lora(model, args.mode, args.r)

    # 4. 第 4 关：组装 Trainer
    trainer = build_trainer(model, tokenizer, tokenized_ds, out_dir, args.epochs, args.lr)

    # 5. 第 5 关：训练并保存
    stats = train_and_save(trainer, model, tokenizer, out_dir)
    print("=== 训练完成 ===", stats)


if __name__ == "__main__":
    main()
