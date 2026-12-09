"""P3 自动推理与打分脚本（Colab Pro 专用）：在固定 50 题上对比 Base vs 半精度 LoRA vs 4bit QLoRA。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from eval_metrics import evaluate_predictions
from train_lora import ROLE_SYSTEM_PROMPTS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="在固定 50 题考卷上运行推理并输出 4 项角色风格量化指标")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen3.5-4B")
    parser.add_argument("--role", choices=["role_a", "role_b"], default="role_a")
    parser.add_argument("--adapter_dir", type=str, default="", help="留空则评测未微调的 Base 基座")
    parser.add_argument("--eval_file", type=str, default="data/role_a_eval_50.jsonl")
    parser.add_argument("--tag", type=str, default="Base")
    parser.add_argument("--max_new_tokens", type=int, default=160)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    system_prompt = ROLE_SYSTEM_PROMPTS[args.role]

    # 1. 加载分词器与模型（若有 adapter_dir 则挂载对应的 LoRA 权重）
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    if args.adapter_dir:
        model = PeftModel.from_pretrained(model, args.adapter_dir)
    model.eval()

    # 2. 读取固定 50 题考卷（带参考原著回复，方便后续做逐条人工对比分析）
    eval_rows = [
        json.loads(line)
        for line in Path(args.eval_file).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    # 3. 逐题推理（与训练完全一致的 System Prompt + 原生 chat template + 防复读参数）
    outputs: list[str] = []
    records: list[dict[str, str]] = []
    for idx, row in enumerate(eval_rows, start=1):
        q = row["instruction"]
        prompt = tokenizer.apply_chat_template(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": q},
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,  # 关闭 Qwen3.5 默认思考块，直接输出角色回复
        )
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            gen_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=0.5,
                top_p=0.9,
                repetition_penalty=1.15,          # 防复读机
                eos_token_id=tokenizer.eos_token_id,
            )
        # 只解码模型新生成的部分（截掉输入 prompt）
        new_tokens = gen_ids[0][inputs["input_ids"].shape[1] :]
        ans = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        outputs.append(ans)
        records.append(
            {
                "instruction": q,
                "reference": row.get("output", ""),
                "prediction": ans,
            }
        )
        if idx % 10 == 0 or idx == len(eval_rows):
            print(f"[{args.tag}] 已完成评测 {idx}/{len(eval_rows)}")

    # 4. 保存逐题预测结果 + 打印 4 项量化汇总
    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)
    pred_path = out_dir / f"preds_{args.role}_{args.tag}.jsonl"
    pred_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
        encoding="utf-8",
    )

    summary = evaluate_predictions(outputs, role=args.role)
    summary_path = out_dir / f"metrics_{args.role}_{args.tag}.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n=== [{args.role} | {args.tag}] 自动量化评测结果 ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
