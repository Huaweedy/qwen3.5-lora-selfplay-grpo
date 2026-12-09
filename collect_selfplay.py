"""双 LoRA 批量多轮互搏采样器（手写闯关骨架）。

作用：作为 Self-Play 大闭环的第 1 步，加载当前轮次的角色A + 角色B LoRA，
从原著开场白中抽取多段场景，每段互聊 N 轮，导出真实的【多轮对话上下文】
供下一环节的 my_grpo.py 进行多轮 GRPO 进化训练！

本地免 GPU 自测命令（验证你写的互搏收集与保存逻辑 100% 正确）：
  python collect_selfplay.py --test_local
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from my_grpo import ROLE_SYSTEM_PROMPTS


# ============================================================================
# 🎯 任务 1：手写单段多轮互搏采样函数（核心约 25 行）
# ============================================================================
def run_one_episode(
    model,
    tokenizer,
    opening: str,
    rounds: int,
    generate_fn,
    extract_fn,
    max_new_tokens: int = 280,
) -> tuple[list[list[dict]], list[list[dict]]]:
    role_a_hist = [{"role": "system", "content": ROLE_SYSTEM_PROMPTS["role_a"]}]
    role_b_hist = [{"role": "system", "content": ROLE_SYSTEM_PROMPTS["role_b"]}]
    current_role_b_spoken = opening
    role_b_hist.append({"role": "assistant", "content": f"「{current_role_b_spoken}」"})
    role_a_samples: list[list[dict]] = []
    role_b_samples: list[list[dict]] = []  
    for _ in range(rounds):
        # 角色A半轮
        role_a_hist.append({"role": "user", "content": current_role_b_spoken})
        role_a_samples.append(list(role_a_hist))  # ⭐ 浅拷贝当前历史作为考题
        role_a_reply = generate_fn(model, tokenizer, "role_a", role_a_hist, max_new_tokens)
        role_a_hist.append({"role": "assistant", "content": role_a_reply})
        role_a_spoken = extract_fn(role_a_reply)

        # 角色B半轮
        role_b_hist.append({"role": "user", "content": role_a_spoken})
        role_b_samples.append(list(role_b_hist))  # ⭐ 浅拷贝当前历史作为考题
        role_b_reply = generate_fn(model, tokenizer, "role_b", role_b_hist, max_new_tokens)
        role_b_hist.append({"role": "assistant", "content": role_b_reply})
        current_role_b_spoken = extract_fn(role_b_reply)
    return role_a_samples, role_b_samples
    """给定一句角色B开场白，让角色A和角色B互聊 rounds 轮，收集每一轮的【真实多轮考题】。

    你需要完成的步骤：
    1. 初始化两本记忆本：
       role_a_hist = [{"role": "system", "content": ROLE_SYSTEM_PROMPTS["role_a"]}]
       role_b_hist = [{"role": "system", "content": ROLE_SYSTEM_PROMPTS["role_b"]}]
    2. 设 current_role_b_spoken = opening，并把 f"「{current_role_b_spoken}」" 作为 assistant 记入 role_b_hist。
    3. 准备两个收集列表：role_a_samples = []，role_b_samples = []。
    4. 循环 rounds 轮（for _ in range(rounds):）：
       - 角色A半轮：
         a) 把 {"role": "user", "content": current_role_b_spoken} 追加到 role_a_hist；
         b) ⭐ 在角色A回复之前，把此刻的 list(role_a_hist) 追加到 role_a_samples！
            （这就是一条给 GRPO 的多轮考题：前面已经聊了若干轮 + 角色B刚说完新台词，轮到角色A接！）
         c) 调用 role_a_reply = generate_fn(model, tokenizer, "role_a", role_a_hist, max_new_tokens)；
         d) 把 {"role": "assistant", "content": role_a_reply} 追加回 role_a_hist；
         e) 用 role_a_spoken = extract_fn(role_a_reply) 剥离内心 OS，只留台词。
       - 角色B半轮（完全对称！）：
         a) 把 {"role": "user", "content": role_a_spoken} 追加到 role_b_hist；
         b) ⭐ 在角色B回复之前，把此刻的 list(role_b_hist) 追加到 role_b_samples！
         c) 调用 role_b_reply = generate_fn(model, tokenizer, "role_b", role_b_hist, max_new_tokens)；
         d) 把 {"role": "assistant", "content": role_b_reply} 追加回 role_b_hist；
         e) 用 current_role_b_spoken = extract_fn(role_b_reply) 更新下一轮角色A收到的台词。
    5. 返回 (role_a_samples, role_b_samples)。
    """
    # TODO（任务 1）：在这里写你的代码，完成后删掉下面这行 raise
    raise NotImplementedError("请先完成任务 1：run_one_episode")


# ============================================================================
# 🎯 任务 2：把收集到的多轮 messages 列表写成 JSONL 文件（核心约 5 行）
# ============================================================================
def save_multiturn_jsonl(samples: list[list[dict]], out_path: Path) -> None:
    if not samples:
        print(f"⚠️ 传入的 samples 为空，跳过写入 {out_path}")
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for msgs in samples:
            f.write(json.dumps({"messages": msgs}, ensure_ascii=False) + "\n")
    print(f"✅ 已保存 {len(samples)} 条多轮考题到 {out_path}")
    """将每一条多轮对话历史按 {"messages": msgs} 格式逐行写入 out_path（utf-8）。

    提示：
    - 先确保父目录存在：out_path.parent.mkdir(parents=True, exist_ok=True)
    - 每条写成 json.dumps({"messages": msgs}, ensure_ascii=False)
    """


# ============================================================================
# 🧪 本地免 GPU 自测器（用假生成函数 1 秒验证你的任务 1 & 任务 2 写得对不对！）
# ============================================================================
def _run_local_test() -> None:
    import re

    def _local_extract(reply: str) -> str:
        m = re.findall(r"「([^」]+)」", reply)
        return " ".join(x.strip() for x in m if x.strip()) if m else reply.strip()

    def _fake_generate(model, tokenizer, adapter_name, history, max_new_tokens=180):
        # 校验最后一条必须是对方发来的 user 消息
        assert history[-1]["role"] == "user", f"❌ {adapter_name} 发言前最后一条必须是 user！"
        if adapter_name == "role_a":
            return "（我移开视线不想顺着她的话说。）「随便你。」"
        return "（看她没有拒绝，我还就继续回答了。）「那我就当角色A答应咯？」"

    m_samples, s_samples = run_one_episode(
        model=None,
        tokenizer=None,
        opening="A同学，今天还老样子吗？",
        rounds=3,
        generate_fn=_fake_generate,
        extract_fn=_local_extract,
    )

    assert len(m_samples) == 3 and len(s_samples) == 3, "❌ 聊 3 轮应各自收集到 3 条多轮考题！"
    # 检查第 3 轮的考题长度：角色A第 3 轮前应有 1(system) + 2轮(4条) + 1(新user) = 6 条消息
    assert len(m_samples[2]) == 6, f"❌ 第 3 轮角色A考题应含 6 条消息，实际为 {len(m_samples[2])}（是不是没用 list() 浅拷贝导致后面被原地修改了？）"
    # 检查信息不对称：角色B收到的 user 里绝不能包含角色A的内心 OS
    assert "移开视线" not in s_samples[0][-1]["content"], "❌ 角色A的内心 OS 泄露给角色B了！请用 extract_fn 剥离！"

    # 测试保存 JSONL
    tmp_path = Path(__file__).parent / "data" / "_test_selfplay_tmp.jsonl"
    save_multiturn_jsonl(m_samples, tmp_path)
    loaded = [json.loads(l) for l in tmp_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(loaded) == 3 and "messages" in loaded[0], "❌ JSONL 格式错误，每行应包含 'messages' 键！"
    tmp_path.unlink(missing_ok=True)

    print("🎉 collect_selfplay.py 本地自测全绿通关！！多轮快照、浅拷贝防覆盖、信息不对称隔离与 JSONL 保存全部 100% 正确！")


# ============================================================================
# 🚀 主入口（Colab 上由外层闭环脚本自动调用）
# ============================================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="双 LoRA 批量互搏并导出多轮 GRPO 题库")
    parser.add_argument("--test_local", action="store_true", help="本地免 GPU 自测")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen3.5-4B")
    parser.add_argument("--role_a_adapter", type=str, required=False, default="./outputs/p4_role_a_v3_qlora_r16/final_adapter")
    parser.add_argument("--role_b_adapter", type=str, required=False, default="./outputs/p4_role_b_v3_qlora_r16/final_adapter")
    parser.add_argument("--openings_file", type=str, default="data/role_a_rl_prompts_320.jsonl")
    parser.add_argument("--num_episodes", type=int, default=30, help="抽取多少段不同开场白进行互搏")
    parser.add_argument("--rounds", type=int, default=5, help="每段互聊几轮（推荐 4 轮）")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_role_a", type=str, default="data/selfplay_iter1_role_a.jsonl")
    parser.add_argument("--out_role_b", type=str, default="data/selfplay_iter1_role_b.jsonl")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.test_local:
        _run_local_test()
        return

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from dual_chat import extract_spoken_line, generate_turn

    # 1. 只加载 1 份共享基座 + 挂双 LoRA
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_name, torch_dtype=torch.float16, device_map="auto"
    )
    model = PeftModel.from_pretrained(base_model, args.role_a_adapter, adapter_name="role_a")
    model.load_adapter(args.role_b_adapter, adapter_name="role_b")
    model.eval()

    # 2. 随机抽取 num_episodes 条原著开场白
    rows = [
        json.loads(l)
        for l in Path(args.openings_file).read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    rng = random.Random(args.seed)
    picked = rng.sample(rows, min(args.num_episodes, len(rows)))

    all_role_a: list[list[dict]] = []
    all_role_b: list[list[dict]] = []
    for idx, row in enumerate(picked, start=1):
        opening = row.get("raw_utterance") or row["prompt"]
        m_s, s_s = run_one_episode(
            model, tokenizer, opening, args.rounds, generate_turn, extract_spoken_line
        )
        all_role_a.extend(m_s)
        all_role_b.extend(s_s)
        print(f"[互搏采样] 已完成 {idx}/{len(picked)} 段（累计角色A {len(all_role_a)} 条 / 角色B {len(all_role_b)} 条）")

    save_multiturn_jsonl(all_role_a, Path(args.out_role_a))
    save_multiturn_jsonl(all_role_b, Path(args.out_role_b))
    print(f"🎉 批量互搏采样完成 -> {args.out_role_a} & {args.out_role_b}")


if __name__ == "__main__":
    main()
