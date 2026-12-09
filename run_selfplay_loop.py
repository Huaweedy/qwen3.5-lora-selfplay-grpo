"""外层 2 轮「双 LoRA 互搏采样 -> GRPO 进化」全自动大闭环编排器（手写闯关骨架）。

为什么用 subprocess 分进程调度？
  每个子进程跑完自动退出，操作系统 100% 强制归还全部 16GB 显存，彻底杜绝 CUDA 显存碎片 OOM！

本地预演检查命令（不消耗 GPU，只打印即将执行的全部 6 条完整命令确认无误）：
  python run_selfplay_loop.py --dry_run
"""

from __future__ import annotations

import argparse
import subprocess
import sys


def run_step(cmd: list[str], dry_run: bool) -> None:
    """打印并执行一条子进程命令（dry_run=True 时只打印预演，不真正运行）。"""
    print("\n>>>", " ".join(cmd))
    if not dry_run:
        subprocess.run(cmd, check=True)


# ============================================================================
# 🎯 任务 3：手写 2 轮大闭环编排循环（核心约 20 行）
# ============================================================================
def run_selfplay_iterations(
    iterations: int,
    num_episodes: int,
    rounds: int,
    grpo_steps: int,
    dry_run: bool,
) -> None:
    role_a_cur = "./outputs/p4_role_a_v3_qlora_r16/final_adapter"
    role_b_cur = "./outputs/p4_role_b_v3_qlora_r16/final_adapter"
    for it in range(1, iterations + 1):
        m_data = f"data/selfplay_iter{it}_role_a.jsonl"
        s_data = f"data/selfplay_iter{it}_role_b.jsonl"
        m_out = f"./outputs/selfplay_role_a_iter{it}"
        s_out = f"./outputs/selfplay_role_b_iter{it}"

        # 子进程 1：互搏采样
        run_step(
            [
                sys.executable,
                "collect_selfplay.py",
                "--role_a_adapter",
                role_a_cur,
                "--role_b_adapter",
                role_b_cur,
                "--num_episodes",
                str(num_episodes),
                "--rounds",
                str(rounds),
                "--seed",
                str(42 + it),
                "--out_role_a",
                m_data,
                "--out_role_b",
                s_data,
            ],
            dry_run,
        )

        # 子进程 2：角色A GRPO 进化
        run_step(
            [
                sys.executable,
                "my_grpo.py",
                "--role",
                "role_a",
                "--rl_file",
                m_data,
                "--sft_adapter",
                role_a_cur,
                "--output_dir",
                m_out,
                "--max_steps",
                str(grpo_steps),
            ],
            dry_run,
        )

        # 子进程 3：角色B GRPO 进化
        run_step(
            [
                sys.executable,
                "my_grpo.py",
                "--role",
                "role_b",
                "--rl_file",
                s_data,
                "--sft_adapter",
                role_b_cur,
                "--output_dir",
                s_out,
                "--max_steps",
                str(grpo_steps),
            ],
            dry_run,
        )

        # ⭐ 更新指针指向刚进化出的新权重！
        role_a_cur = f"{m_out}/grpo_adapter"
        role_b_cur = f"{s_out}/grpo_adapter"


    """编排 iterations 轮完整的【批量互搏 -> 角色A GRPO -> 角色B GRPO -> 指针更新】闭环。

    你需要完成的步骤：
    1. 初始化当前权重指针（指向你上午训好的 v3 SFT 权重）：
       role_a_cur = "./outputs/p4_role_a_v3_qlora_r16/final_adapter"
       role_b_cur = "./outputs/p4_role_b_v3_qlora_r16/final_adapter"
    2. 开启外层循环：for it in range(1, iterations + 1):
       - 定义本轮导出的两个多轮题库路径：
         m_data = f"data/selfplay_iter{it}_role_a.jsonl"
         s_data = f"data/selfplay_iter{it}_role_b.jsonl"
       - 定义本轮两个 GRPO 输出目录：
         m_out = f"./outputs/selfplay_role_a_iter{it}"
         s_out = f"./outputs/selfplay_role_b_iter{it}"
       - 依次调用 3 次 run_step([...], dry_run)：
         a) 子进程 1：调 collect_selfplay.py（传 --role_a_adapter, --role_b_adapter,
            --num_episodes, --rounds, --seed (如 42+it 保证每轮抽不同开场白!),
            --out_role_a, --out_role_b）
         b) 子进程 2：调 my_grpo.py 进化角色A（--role role_a, --rl_file m_data,
            --sft_adapter role_a_cur, --output_dir m_out, --max_steps str(grpo_steps)）
         c) 子进程 3：调 my_grpo.py 进化角色B（--role role_b, --rl_file s_data,
            --sft_adapter role_b_cur, --output_dir s_out, --max_steps str(grpo_steps)）
       - ⭐ 关键收尾：更新指针指向刚进化出的新权重！
         role_a_cur = f"{m_out}/grpo_adapter"
         role_b_cur = f"{s_out}/grpo_adapter"
    """
    # 提示：命令里用 sys.executable 代替写死 "python"，可保证子进程使用同一个 Python 环境


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="全自动 2 轮双 LoRA 自我博弈 GRPO 闭环")
    parser.add_argument("--iterations", type=int, default=2, help="大闭环迭代次数（推荐 2 次）")
    parser.add_argument("--num_episodes", type=int, default=16, help="每轮互搏抽几段开场白")
    parser.add_argument("--rounds", type=int, default=4, help="每段互聊几轮")
    parser.add_argument("--grpo_steps", type=int, default=20, help="每轮每角色 GRPO 更新步数")
    parser.add_argument("--dry_run", action="store_true", help="只打印完整命令链预演，不实际执行")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_selfplay_iterations(
        iterations=args.iterations,
        num_episodes=args.num_episodes,
        rounds=args.rounds,
        grpo_steps=args.grpo_steps,
        dry_run=args.dry_run,
    )
