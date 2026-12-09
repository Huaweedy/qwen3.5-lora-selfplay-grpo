"""单基座热切换双 LoRA 左右互搏脚本：角色A vs 角色B 自动对话！

核心亮点：
1. 显存极致复用：只加载 1 份 Qwen3.5-4B 基座，同时挂载 role_a 与 role_b 两个 LoRA 适配器，
   在循环中通过 model.set_adapter("role_a" / "role_b") 零开销热切换人格；
2. 信息不对称灵魂设定：每一轮只提取对方说出口的 `「台词」` 传给另一方，
   括号里的 `（内心OS）` 仅展示给读者看、绝不泄露给对方，还原真实心口不一拉扯！

Colab 运行示例：
  python dual_chat.py \
    --role_a_adapter ./outputs/p4_role_a_v3_qlora_r16/final_adapter \
    --role_b_adapter ./outputs/p4_role_b_v3_qlora_r16/final_adapter \
    --opening "A同学，今天放学后还是老样子吗？" \
    --rounds 6
"""

from __future__ import annotations

import argparse
import re

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

# 直接复用第二阶段深度立体人设（保留 SFT 旧版脚本不受影响）
from my_grpo import ROLE_SYSTEM_PROMPTS


def extract_spoken_line(reply: str) -> str:
    """只抽取「」里真正说出口的台词传给对方，严格隐藏（）里的内心独白。"""
    matches = re.findall(r"「([^」]+)」", reply)
    if matches:
        return " ".join(m.strip() for m in matches if m.strip())
    # 兜底：若模型偶尔没加直角引号，去掉开头括号里的内心戏后返回剩余文本
    cleaned = re.sub(r"^[（(][^）)]*[）)]\s*", "", reply).strip()
    return cleaned or reply.strip()


def generate_turn(
    model,
    tokenizer,
    adapter_name: str,
    history: list[dict[str, str]],
    max_new_tokens: int = 200,
) -> str:
    """切换到指定角色 LoRA，基于该角色的独立对话历史生成一轮带内心OS的回复。"""
    # 1. 热切换 LoRA 适配器（零重新加载基座，毫秒级完成）
    model.set_adapter(adapter_name)

    # 2. 用 Qwen3.5 原生模板拼装该角色的专属对话上下文（显式关闭 <think>）
    prompt = tokenizer.apply_chat_template(
        history,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    # 3. 稳健采样生成（防复读 + 遇到 <|im_end|> 立刻刹车）
    with torch.no_grad():
        gen_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.65,
            top_p=0.9,
            repetition_penalty=1.15,
            eos_token_id=tokenizer.eos_token_id,
        )
    new_tokens = gen_ids[0][inputs["input_ids"].shape[1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="角色A LoRA vs 角色B LoRA 单基座热切换左右互搏")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen3.5-4B")
    parser.add_argument(
        "--role_a_adapter",
        type=str,
        default="./outputs/p4_role_a_v3_qlora_r16/final_adapter",
    )
    parser.add_argument(
        "--role_b_adapter",
        type=str,
        default="./outputs/p4_role_b_v3_qlora_r16/final_adapter",
    )
    parser.add_argument(
        "--opening",
        type=str,
        default="A同学，今天放学后还是老样子吗？",
        help="由角色B说出的开场第一句台词",
    )
    parser.add_argument("--rounds", type=int, default=6, help="互聊回合数（每回合包含角色A+角色B各说1句）")
    parser.add_argument("--max_new_tokens", type=int, default=200)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # 1. 只加载 1 份基座模型 + 分词器
    print(f"正在加载共享基座：{args.model_name} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch.float16,
        device_map="auto",
    )

    # 2. 同时挂载两个命名 LoRA 适配器（role_a + role_b）
    print(f"挂载角色A LoRA：{args.role_a_adapter}")
    model = PeftModel.from_pretrained(base_model, args.role_a_adapter, adapter_name="role_a")
    print(f"挂载角色B LoRA：{args.role_b_adapter}")
    model.load_adapter(args.role_b_adapter, adapter_name="role_b")
    model.eval()

    # 3. 为两位主角维护各自独立的对话历史（只存自己的内心OS + 对方真正说出口的台词）
    role_a_hist = [{"role": "system", "content": ROLE_SYSTEM_PROMPTS["role_a"]}]
    role_b_hist = [{"role": "system", "content": ROLE_SYSTEM_PROMPTS["role_b"]}]

    # 设定开场白：角色B先开口
    current_role_b_spoken = args.opening
    print("\n" + "=" * 60)
    print(f"🎬 开场｜【角色B】「{current_role_b_spoken}」")
    print("=" * 60)
    role_b_hist.append({"role": "assistant", "content": f"「{current_role_b_spoken}」"})

    # 4. 开始交替互搏
    for r in range(1, args.rounds + 1):
        # --- 角色A听见角色B说出口的台词并回复 ---
        role_a_hist.append({"role": "user", "content": current_role_b_spoken})
        role_a_reply = generate_turn(model, tokenizer, "role_a", role_a_hist, args.max_new_tokens)
        role_a_hist.append({"role": "assistant", "content": role_a_reply})
        role_a_spoken = extract_spoken_line(role_a_reply)
        print(f"\n[第 {r} 轮 · 角色A]\n{role_a_reply}")

        # --- 角色B只听见角色A说出口的台词（看不见角色A内心OS！）并回怼 ---
        role_b_hist.append({"role": "user", "content": role_a_spoken})
        role_b_reply = generate_turn(model, tokenizer, "role_b", role_b_hist, args.max_new_tokens)
        role_b_hist.append({"role": "assistant", "content": role_b_reply})
        current_role_b_spoken = extract_spoken_line(role_b_reply)
        print(f"\n[第 {r} 轮 · 角色B]\n{role_b_reply}")

        # 控制各自历史窗口不超过最近 6 轮，防止长对话显存膨胀或话题跑偏
        if len(role_a_hist) > 13:
            role_a_hist = [role_a_hist[0]] + role_a_hist[-12:]
        if len(role_b_hist) > 13:
            role_b_hist = [role_b_hist[0]] + role_b_hist[-12:]

    print("\n" + "=" * 60)
    print("✨ 互搏演示结束！")


if __name__ == "__main__":
    main()
