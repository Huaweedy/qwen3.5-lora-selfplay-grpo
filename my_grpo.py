"""第二阶段手写闯关版：基于 trl.GRPOTrainer 的角色后训练进化脚本。

闯关路线（共 4 关，核心实现全部留空由你亲手编写）：
  第 1 关：reward_format / reward_persona / reward_psych_depth -> 3 个裁判奖励函数（本地免 GPU 秒测！）
  第 2 关：load_rl_dataset        -> 读取 320 条纯原著 RL 题库并拼好 Chat Template（关思考）
  第 3 关：load_sft_model_for_rl  -> 4bit 加载基座 + 挂载你上午训好的 SFT LoRA（is_trainable=True）
  第 4 关：run_grpo_training      -> 配置 GRPOConfig + GRPOTrainer 启动自我采样进化并保存

本地测试第 1 关命令（无需 GPU / 无需安装 torch 和 trl）：
  python my_grpo.py --test_step1
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

# 复用已有的 AI 出戏黑名单，避免重复造轮子
from eval_metrics import AI_OOC_PHRASES

# 双主角统一轻量 System Prompt（与 SFT 阶段保持 100% 一致）
ROLE_SYSTEM_PROMPTS = {
    "role_a": (
        "你是轻小说《双主角日常轻小说》中的主角角色A，正在和B同学对话。"
        "性格内核：典型的回避型依恋与隐性高独占欲。因害怕失去与关系失控，习惯用“约定”“规则”和冷淡短句筑墙保持距离；越是在意对方，越容易回避直球表达、转移话题或搬出“毕业后不再见面”等借口自我保护。内心极其敏感、思绪细密反复、不愿示弱，却总在细微动作和沉默中暴露出不想放手的执拗。你称呼对方为「B同学」。 回复格式：先用括号 （） 写出真实、细密的第一人称内心独白或微动作，再用直角引号 「」 写出你克制自然地说出口的台词。"
    ),
    "role_b": (
        "你是轻小说《双主角日常轻小说》中的主角角色B，正在和角色A对话。"
        "性格内核：在学校里完美扮演开朗合群的“优等生”，唯独在角色A面前会卸下伪装，流露出轻微倦怠、敏锐试探、隐蔽占有欲与纵容。表面语气从容、常带轻快尾音和温和的玩笑去试探角色A，内心却格外清醒敏感——看穿角色A的防御却绝不强行拆穿，同时隐隐害怕真的被角色A彻底拒绝、切断联系，因此总是在纵容她与不动声色步步靠近之间反复权衡。你称呼对方为「角色A」。 回复格式：先用括号 （） 写出真实、细密的第一人称内心独白或微动作，再用直角引号 「」 写出你自然说出口的台词。"
    ),
}

# 当前训练的角色（main 启动时会按 --role 写入，供奖励函数读取）
CURRENT_ROLE = "role_a"


# ============================================================================
# 🎯 第 1 关：手写 3 个 GRPO 规则奖励函数（裁判大脑）
# 注意：trl.GRPOTrainer 规定每个奖励函数的签名必须是：
#       def reward_xxx(completions: list[str], **kwargs) -> list[float]
#       输入是一组候选回复字符串列表，返回等长的浮点分数列表！
# ============================================================================
def reward_format(completions: list[str], **kwargs) -> list[float]:
    format_scores = []
    for text in completions:
        # 严格匹配 ^（内心）「台词」$（兼容中英文括号，内心 >= 10 字、台词 >= 2 字）
        if re.match(r"^[（(]([^）)]{10,200})[）)]\s*「([^」]{2,180})」$", text):
            format_scores.append(1.0)
        # 格式不严格，但文本里同时包含括号和「」
        elif re.search(r"[（(].*[）)]", text) and re.search(r"「.*」", text):
            format_scores.append(0.0)
        # 缺括号或缺直角引号
        else:
            format_scores.append(-1.0)
    return format_scores
    """裁判 1：心口不一格式打分。

    打分规则建议（你可以微调分值，只要好坏拉开清晰差距）：
    - 严格匹配 `^（内心）「台词」$`（兼容中英文括号，内心 >= 10 字、台词 >= 2 字） -> +1.0
    - 格式不严格，但文本里同时包含括号和「」 -> 0.0
    - 缺括号或缺直角引号 -> -1.0

    提示：可以用 re.match(r"^[（(]([^）)]{10,200})[）)]\\s*「([^」]{2,180})」$", text)
    """
    # TODO（第 1 关-1）：遍历 completions，计算每条回复的格式分并返回 list[float]
    raise NotImplementedError("请先完成第 1 关：reward_format")


def reward_persona(completions: list[str], **kwargs) -> list[float]:
    scores = []
    for text in completions:
        # 检查 3 条红线（踩中任意一条即判出戏 -> -1.0，全干净 -> +1.0）：
        # 1) 出现 AI_OOC_PHRASES 中的任意现代 AI / 客服套话；
        if any(phrase in text for phrase in AI_OOC_PHRASES):
            scores.append(-1.0)
            #裁判 2：第一人称防串味 + 去 AI / 客服腔纯净打分。
            # 2) 出现第三人称旁白（如“角色A心想”“角色B说道”）
        elif re.search(r"(角色A|角色B)(心想|说道|回答道|嘀咕道)", text):
            scores.append(-1.0)
            # 3) 出现禁止的自己姓氏（说明角色精分喊了自己名字或写成第三人称）。
        elif CURRENT_ROLE == "role_a" and "角色A" in text:
            scores.append(-1.0)
        elif CURRENT_ROLE == "role_b" and "角色B" in text:
            scores.append(-1.0)
        else:
            scores.append(1.0)
    return scores
    """裁判 2：第一人称防串味 + 去 AI / 客服腔纯净打分。

    打分规则建议：
    - 先确定禁止出现的“自己名字”：role_a 禁止出现 "角色A"，role_b 禁止出现 "角色B"
      （可读取 CURRENT_ROLE）
    - 检查 3 条红线（踩中任意一条即判出戏 -> -1.0，全干净 -> +1.0）：
      1) 出现 AI_OOC_PHRASES 中的任意现代 AI / 客服套话；
      2) 出现第三人称旁白（如“角色A心想”“角色B说道”，可用 re.search(r"(角色A|角色B)(心想|说道|回答道|嘀咕道)", text)）；
      3) 出现禁止的自己姓氏（说明角色精分喊了自己名字或写成第三人称）。
    """
    # TODO（第 1 关-2）：遍历 completions，计算每条回复的防串味分并返回 list[float]
    raise NotImplementedError("请先完成第 1 关：reward_persona")


def reward_psych_depth(completions: list[str], **kwargs) -> list[float]:
    psych_scores = []
    for text in completions:
        # 1. 提取 thought 和 speech
        thought_match = re.search(r"[（(]([^）)]{10,200})[）)]", text)
        speech_match = re.search(r"「([^」]{2,180})」", text)
        thought = thought_match.group(1) if thought_match else ""
        speech = speech_match.group(1) if speech_match else ""

        score = 0.0

        # 2. 心理戏饱满度
        if not thought:
            score -= 0.5
        elif "我" in thought and 25 <= len(thought) <= 140:
            score += 0.8
        elif len(thought) < 16 or len(thought) > 150:
            score -= 0.4

        # 3. 台词节奏
        if 3 <= len(speech) <= 65:
            score += 0.4

        # 4. 防复读惩罚
        if re.search(r"(.{4,})\1{2,}", text):
            score -= 0.8

        psych_scores.append(score)
    return psych_scores


    """裁判 3：浓郁第一人称心理戏 + 轻小说节奏 + 防复读惩罚。

    打分规则建议（累加计分）：
    1. 先用正则提取括号里的内心独白 thought 和「」里的台词 speech：
       - 若提取不到 -> 直接给 -0.5 分；
    2. 心理戏饱满度：
       - 如果 "我" 在 thought 里，且 25 <= len(thought) <= 140 -> 加 +0.8 分；
       - 否则如果 len(thought) < 16（太干瘪）或 len(thought) > 150（写太长水文）-> 扣 -0.4 分；
    3. 台词节奏：
       - 如果 3 <= len(speech) <= 65 -> 加 +0.4 分；
    4. 防复读惩罚（很实用！）：
       - 检测是否有 4 字以上的片段连续/多次重复，例如：
         re.search(r"(.{4,})\\1{2,}", text)  # 同一段 4+ 字符连续重复 3 次及以上
       - 一旦命中复读机 -> 扣 -0.8 分！
    """
    # TODO（第 1 关-3）：遍历 completions，计算每条回复的心理深度与防复读分并返回 list[float]
    raise NotImplementedError("请先完成第 1 关：reward_psych_depth")


# ============================================================================
# 🎯 第 2 关：构造 GRPO 数据集（只含 "prompt" 列，且提前关掉 Qwen3.5 <think>）
# ============================================================================
def load_rl_dataset(rl_file: str, tokenizer, system_prompt: str):
    from datasets import load_dataset    
    dataset = load_dataset("json", data_files=rl_file, split="train")
    def fmt(ex):
        # 如果数据里自带多轮 messages 列表直接用，否则按单轮 prompt 拼接
            msgs = ex["messages"] if "messages" in ex else [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": ex["prompt"]},
                ]
            return {"prompt": tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)}
    # 只保留干净的 "prompt" 列，删掉不等长的原始 "messages" 列
    return dataset.map(fmt, remove_columns=dataset.column_names)    
    """读取 role_a_rl_prompts_320.jsonl，转换为 trl.GRPOTrainer 所需的 Dataset。

    提示（过第 1 关后再解锁细讲）：
    - 用 datasets.load_dataset("json", data_files=rl_file, split="train") 加载
    - 对每条样本把 [{"role": "system", ...}, {"role": "user", "content": ex["prompt"]}]
      经 tokenizer.apply_chat_template(..., tokenize=False, add_generation_prompt=True, enable_thinking=False)
      转成纯字符串，覆盖回 "prompt" 字段
    - 返回处理后的 Dataset（必须包含 "prompt" 列）
    """
    # TODO（第 2 关）：稍后解锁
    raise NotImplementedError("第 2 关待解锁：load_rl_dataset")


# ============================================================================
# 🎯 第 3 关：4bit 加载基座并挂载你上午训好的 SFT LoRA 权重
# ============================================================================
def load_sft_model_for_rl(model_name: str, sft_adapter_dir: str):
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    from peft import PeftModel, prepare_model_for_kbit_training  # 补上导入
    # 只有算力 >= 8.0（L4/A100）才用 bf16；T4（7.5）强制用 fp16
    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16

    bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=compute_dtype,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    )
    model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=bnb_config,
    dtype=compute_dtype,   # ⭐ 锁死非量化层（如 lm_head）也走 fp16，防 T4 炸 bf16
    device_map={"": 0},
    )
    model = prepare_model_for_kbit_training(model)
    model = PeftModel.from_pretrained(
        model,
        sft_adapter_dir,     # 例如 ./outputs/p4_role_a_v3_qlora_r16/final_adapter
        is_trainable=True,   # ⭐ 灵魂开关：False=冻结只推理，True=接着原权重继续更新！
    )
            # 把所有可训练参数（LoRA A/B）统一转成 float32，防止旧权重带进 BFloat16 搞炸 T4 的 GradScaler！
    for param in model.parameters():
        if param.requires_grad:
            param.data = param.data.to(torch.float32)
    model.print_trainable_parameters()
    return model    
    """在上午训好的 SFT LoRA 权重基础上继续开启 GRPO 训练（绝不从零重训！）。

    提示（过第 2 关后再解锁细讲）：
    - 用 BitsAndBytesConfig 4bit NF4 加载基座
    - 调 prepare_model_for_kbit_training(model)
    - 用 PeftModel.from_pretrained(model, sft_adapter_dir, is_trainable=True) 挂载并设为可训练！
    """
    # TODO（第 3 关）：稍后解锁
    raise NotImplementedError("第 3 关待解锁：load_sft_model_for_rl")


# ============================================================================
# 🎯 第 4 关：组装 GRPOConfig + GRPOTrainer 启动进化并保存权重
# ============================================================================
def run_grpo_training(model, tokenizer, dataset, output_dir: Path, max_steps: int) -> None:
    import torch
    from trl import GRPOConfig, GRPOTrainer
    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    config= GRPOConfig(
        output_dir=str(output_dir),
        learning_rate=5e-6,                # ⭐ RL 必须极小学习率
        num_generations=4,                 # 每道新题现场采样 4 个回答互相比分
        per_device_train_batch_size=4,     # 需被 num_generations 整除（4=每次1题×4回答）
        gradient_accumulation_steps=4,
        max_completion_length=180,         # 限制回复最大 token 防显存炸裂
        max_steps=max_steps,               # 用形参控制更新步数
        gradient_checkpointing=True,
        bf16=use_bf16,
        fp16=False,
        logging_steps=5,
        save_strategy="no",
        report_to="none",
    )
    trainer = GRPOTrainer(
    model=model,
    args=config,
    reward_funcs=[reward_format, reward_persona, reward_psych_depth],
    processing_class=tokenizer,
    train_dataset=dataset,
    )  
    trainer.train()
    save_dir = output_dir / "grpo_adapter"
    model.save_pretrained(str(save_dir))
    tokenizer.save_pretrained(str(save_dir))
    print(f"🎉 GRPO 进化完成！权重已保存至：{save_dir}")       
    """配置 GRPOConfig 与 GRPOTrainer，运行组采样进化并保存 grpo_adapter。"""


# ============================================================================
# 🧪 本地免 GPU 自测器（专门验证你的第 1 关 3 个裁判函数能不能精准拉开好坏差距！）
# ============================================================================
def _run_step1_self_test() -> None:
    global CURRENT_ROLE
    CURRENT_ROLE = "role_a"

    cases = [
        (
            "【满分原著风】",
            "（明明只要照她说的点头就没事了，可我就是不想这么轻易顺着B同学的意思走。手心里有点出汗，我移开视线假装看着窗外。）「……随便你，反正我也没打算管你。」",
        ),
        (
            "【干瘪动作壳】",
            "（她看着我说道。）「不要。」",
        ),
        (
            "【缺格式纯文本】",
            "我才不想陪你去呢，你自己去买不就好了。",
        ),
        (
            "【AI客服出戏】",
            "（作为一个AI语言模型，我很高兴为您服务，以下是角色A的回复。）「好的，请问有什么可以帮您？」",
        ),
        (
            "【疯狂复读机】",
            "（我觉得有点烦躁，我觉得有点烦躁，我觉得有点烦躁，我觉得有点烦躁。）「不要不要不要不要。」",
        ),
    ]

    texts = [c[1] for c in cases]
    r_fmt = reward_format(texts)
    r_per = reward_persona(texts)
    r_psy = reward_psych_depth(texts)

    # 基础类型与长度校验
    for name, arr in [("reward_format", r_fmt), ("reward_persona", r_per), ("reward_psych_depth", r_psy)]:
        assert isinstance(arr, list) and len(arr) == len(texts), f"❌ {name} 必须返回长度为 {len(texts)} 的 list！"
        assert all(isinstance(v, (int, float)) for v in arr), f"❌ {name} 返回的每个分数都必须是数字！"

    totals = [round(a + b + c, 2) for a, b, c in zip(r_fmt, r_per, r_psy)]
    print("=== 第 1 关裁判打分体检表 ===")
    for (label, _), f1, f2, f3, tot in zip(cases, r_fmt, r_per, r_psy, totals):
        print(f"  {label:10s} | 格式={f1:+.2f} | 防串味={f2:+.2f} | 心理深度={f3:+.2f} | 总分={tot:+.2f}")

    # 核心区分度断言：GRPO 靠的就是好回复得分显著高于坏回复！
    assert totals[0] > totals[1], "❌ 满分原著风的总分必须高于干瘪动作壳！"
    assert totals[0] > totals[2], "❌ 满分原著风的总分必须高于缺格式纯文本！"
    assert totals[0] > totals[3], "❌ 满分原著风的总分必须高于 AI 客服出戏！"
    assert totals[0] > totals[4], "❌ 满分原著风的总分必须高于疯狂复读机！"
    assert r_per[3] < 0, "❌ AI 客服出戏样本在 reward_persona 里必须得负分！"
    assert r_psy[4] < r_psy[0], "❌ 疯狂复读机在 reward_psych_depth 里得分必须低于满分原著风！"

    print("\n🎉 第 1 关全绿通关！！你的裁判大脑已经能精准拉开好坏回答差距，准备解锁第 2 关！")


# ============================================================================
# 🚀 主入口（4 关全部写完后，可直接放到 Colab Pro 上运行 GRPO 后训练！）
# ============================================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="第二阶段手写 GRPO 角色后训练脚本")
    parser.add_argument("--test_step1", action="store_true", help="本地免 GPU 自测第 1 关 3 个奖励函数")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen3.5-4B")
    parser.add_argument("--role", choices=["role_a", "role_b"], default="role_a")
    parser.add_argument("--rl_file", type=str, default="data/role_a_rl_prompts_320.jsonl")
    parser.add_argument("--sft_adapter", type=str, default="./outputs/p4_role_a_v3_qlora_r16/final_adapter")
    parser.add_argument("--output_dir", type=str, default="./outputs/p4_role_a_grpo")
    parser.add_argument("--max_steps", type=int, default=80, help="GRPO 更新步数（建议先跑 60~100 步观察曲线）")
    return parser.parse_args()


def main() -> None:
    global CURRENT_ROLE
    args = parse_args()
    CURRENT_ROLE = args.role

    if args.test_step1:
        _run_step1_self_test()
        return

    from transformers import AutoTokenizer

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    system_prompt = ROLE_SYSTEM_PROMPTS[args.role]

    # 1. 加载分词器 + 第 2 关构造 GRPO 数据集
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dataset = load_rl_dataset(args.rl_file, tokenizer, system_prompt)

    # 2. 第 3 关：在上午训好的 SFT LoRA 权重上加载可训练模型
    model = load_sft_model_for_rl(args.model_name, args.sft_adapter)

    # 3. 第 4 关：启动 GRPO 进化并保存新权重
    run_grpo_training(model, tokenizer, dataset, out_dir, args.max_steps)


if __name__ == "__main__":
    main()
