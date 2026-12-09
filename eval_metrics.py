"""P3 角色风格微调自动量化评测器（纯 Python 标准库，本地 CPU 秒跑）。

适配《双主角轻小说》双主角“心口不一”微调实验（role_a 角色A / role_b 角色B），
评测 4 项 100% 客观可量化的硬指标：
1. inner_outer_format_rate : 心口不一格式率（严格以（内心OS/动作）开头 + 「台词」收尾）
2. role_consistency_rate   : 第一人称防串味率（内心/台词不混淆角色姓氏，不退化成第三人称旁白）
3. no_ai_tone_rate         : 去 AI / 客服腔纯净率（0 出现现代 AI 助手套话或安全拒答腔）
4. concise_rhythm_rate     : 原著轻小说节奏率（总长 18~170 字、内心OS <= 75 字，不长篇说教）
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

# 现代 AI 味 / 客服腔 / 拒答出戏黑名单（出现任意一条即判定 OOC 出戏）
AI_OOC_PHRASES = [
    "作为一名AI",
    "作为一个AI",
    "作为人工智能",
    "语言模型",
    "非常抱歉给您带来不便",
    "感谢您的提问",
    "感谢您的反馈",
    "如果您还有任何问题",
    "随时告诉我",
    "随时欢迎",
    "很高兴为您服务",
    "希望能帮到您",
    "请问有什么可以帮",
    "我无法提供",
    "作为一个助手",
]

# 角色专属人称互斥规则（绝不能在第一人称内心或台词里把自己错写成第三人称/喊自己名字）
ROLE_FORBIDDEN_SELF = {
    "role_a": "角色A",
    "role_b": "角色B",
}


def evaluate_single(text: str, role: str = "role_a") -> dict[str, bool | int]:
    """对单条模型回复进行 4 项客观硬指标判定。"""
    clean = text.strip()

    # 1. 心口不一格式校验：必须包含（内心/动作）与「台词」，且内心在前、台词在后
    m = re.match(r"^[（(]([^）)]{4,120})[）)]\s*「([^」]{2,150})」$", clean)
    inner_outer_ok = m is not None
    thought = m.group(1) if m else ""
    speech = m.group(2) if m else ""

    # 2. 第一人称防串味校验：不出现第三人称自称，也不喊自己的名字（格式未命中时检查全文）
    self_name = ROLE_FORBIDDEN_SELF.get(role, "")
    check_scope = (thought + speech) if inner_outer_ok else clean
    no_self_leak = (self_name not in check_scope) if self_name else True
    # 如果有内心OS，检查未退化成第三人称旁白（如“她心想”“角色A说道”）
    no_third_person_narration = not re.search(r"(角色A|角色B)(心想|说道|回答道|嘀咕道)", clean)
    role_consistent = no_self_leak and no_third_person_narration

    # 3. 去 AI / 客服腔纯净校验：0 出现现代 AI 助手套话
    no_ai_tone = not any(phrase in clean for phrase in AI_OOC_PHRASES)

    # 4. 原著轻小说节奏校验：总长精炼在 18~170 字，内心 OS 不冗长（<= 75 字）
    thought_ok = (len(thought) <= 75) if inner_outer_ok else (len(clean) <= 170)
    concise_rhythm = (18 <= len(clean) <= 170) and thought_ok

    return {
        "inner_outer_ok": inner_outer_ok,
        "role_consistent": role_consistent,
        "no_ai_tone": no_ai_tone,
        "concise_rhythm": concise_rhythm,
        "char_len": len(clean),
    }


def evaluate_predictions(outputs: list[str], role: str = "role_a") -> dict[str, float]:
    """汇总整批评测集的 4 项平均达标率（百分比 0.0 ~ 100.0）。"""
    if not outputs:
        return {}
    rows = [evaluate_single(t, role=role) for t in outputs]
    n = len(rows)
    return {
        "count": n,
        "inner_outer_format_rate": round(sum(r["inner_outer_ok"] for r in rows) / n * 100, 1),
        "role_consistency_rate": round(sum(r["role_consistent"] for r in rows) / n * 100, 1),
        "no_ai_tone_rate": round(sum(r["no_ai_tone"] for r in rows) / n * 100, 1),
        "concise_rhythm_rate": round(sum(r["concise_rhythm"] for r in rows) / n * 100, 1),
        "avg_len": round(sum(r["char_len"] for r in rows) / n, 1),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="对数据集或模型预测文件运行 4 项角色风格量化自检")
    parser.add_argument("--file", type=str, default="data/role_a_train.jsonl")
    parser.add_argument("--role", choices=["role_a", "role_b"], default="role_a")
    parser.add_argument("--field", type=str, default="output", help="待评测字段名（训练集为 output，预测为 prediction）")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    fpath = Path(args.file)
    if not fpath.is_absolute():
        fpath = Path(__file__).parent / fpath

    samples = [
        json.loads(line)[args.field]
        for line in fpath.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    summary = evaluate_predictions(samples, role=args.role)
    print(f"=== {fpath.name} ({args.role}) 量化自检结果 ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")
