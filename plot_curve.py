import matplotlib.pyplot as plt
import re
import os
import numpy as np
from config import config


LOG_PATH = os.path.join(config.LOG_SAVE_PATH, "training_log.txt")
SAVE_DIR = os.path.join(config.LOG_SAVE_PATH, "plots")

def parse_log(filepath):
    """解析日志文件，提取数据"""
    data = {
        # 训练数据分割
        "episode": [],
        "reward": [],
        "success": [],
        "collisions": [],
        "steps": [],
        "avg_reward_100": [],
        "avg_success_100": [],

        # 评估数据分割
        "evaluate_episode": [],
        "evaluate_steps":[],
        "evaluate_success":[],
        "evaluate_reward":[],
        "evaluate_collisions":[],
    }
    
    # 正则表达式匹配日志行
    # 示例: Episode 50/5000 | Steps: 200 | Reward: -188.74 | Success: 0.10 (1/10) | Collisions:   0 | Avg Reward(100): -166.42 | Avg Success(100): 0.06 | Time: 12.5s
    pattern = re.compile(
        r"Episode (\d+)/\d+ \| Steps:\s*(\d+) \| Reward:\s*([-\d\.]+) \| Success:\s*([\d\.]+) .*? \| Collisions:\s*(\d+) \| Amt Reward\(100\): .*? \| Avg Success\(100\): ([\d\.]+)"
        # 注意：日志格式可能微调，需根据实际 log 调整正则
        # 这里用简单 split 更稳健
    )

    if not os.path.exists(filepath):
        print(f"日志文件不存在: {filepath}")
        return data

    with open(filepath, 'r') as f:
        for line in f:
            if "Episode" in line and "|" in line and "Steps" in line:
                try:
                    parts = line.split('|')
                    # 提取各个字段
                    ep_part = parts[0].strip().split()[1] # "50/5000" -> "50"
                    ep = int(ep_part.split('/')[0])
                    
                    steps = int(parts[1].split(':')[1].strip())
                    reward = float(parts[2].split(':')[1].strip())
                    success = float(parts[3].split(':')[1].split('(')[0].strip())
                    collisions = int(parts[4].split(':')[1].strip())
                    
                    # 部分日志可能不包含 Avg 数据，需兼容
                    # 假设你的日志格式固定
                    
                    data["episode"].append(ep)
                    data["steps"].append(steps)
                    data["reward"].append(reward)
                    data["success"].append(success)
                    data["collisions"].append(collisions)
                except Exception as e:
                    print(f"解析错误行: {line}\n原因: {e}")
                    continue

            if "成功率" in line  and "|" in line and "平均奖励" in line:
                try:
                    parts = line.split('|')
                    evaluate_episode_part = parts[0].strip().split('(')[1].strip().split(' ')[1]  # "评估 (Episode 50)" -> "50"
                    evaluate_step_part = parts[2].strip().split(':')[1].strip()  # "平均步数: 123.4" -> "123.4"
                    evaluate_success_part = parts[1].strip().split(':')[1].strip() # "成功率: 0.85" -> "0.85"
                    evaluate_reward_part = parts[3].strip().split(':')[1].strip()  # "平均奖励: 123.45" -> "123.45"
                    evaluate_collision_part = float(parts[4].strip().split(':')[1].strip()) if len(parts) > 4 else float('nan')
                    data["evaluate_episode"].append(int(evaluate_episode_part.strip(')')))
                    data["evaluate_steps"].append(float(evaluate_step_part))
                    data["evaluate_success"].append(float(evaluate_success_part))
                    data["evaluate_reward"].append(float(evaluate_reward_part))
                    data["evaluate_collisions"].append(evaluate_collision_part)

                    
                except Exception as e:
                    print(f"解析错误行: {line}\n原因: {e}")
                    continue
    return data

def smooth(scalars, weight=0.6):
    """平滑曲线 (类 Tensorboard 平滑)"""
    last = scalars[0]
    smoothed = []
    for point in scalars:
        smoothed_val = last * weight + (1 - weight) * point
        smoothed.append(smoothed_val)
        last = smoothed_val
    return smoothed

def plot_training_curves(data):
    if not data["episode"]:
        print("无数据可绘")
        return

    os.makedirs(SAVE_DIR, exist_ok=True)
    
    episodes = data["episode"]
    
    # 1. 奖励与成功率 (两个 Y 轴)
    fig, ax1 = plt.subplots(figsize=(10, 6))
    
    # 奖励曲线
    color = 'tab:blue'
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Reward', color=color)
    ax1.plot(episodes, smooth(data["reward"]), color=color, alpha=0.3, label='Raw Reward')
    ax1.plot(episodes, smooth(data["reward"], 0.99), color=color, linewidth=2, label='Smoothed Reward')
    ax1.tick_params(axis='y', labelcolor=color)
    
    # 成功率曲线 (右轴)
    ax2 = ax1.twinx()
    color = 'tab:orange'
    ax2.set_ylabel('Success Rate', color=color)
    ax2.plot(episodes, smooth(data["success"]), color=color, alpha=0.3)
    ax2.plot(episodes, smooth(data["success"], 0.99), color=color, linewidth=2, label='Smoothed Success')
    ax2.tick_params(axis='y', labelcolor=color)
    ax2.set_ylim(0, 1.1)
    
    plt.title("Training Performance: Reward & Success Rate")
    fig.tight_layout()
    plt.savefig(f"{SAVE_DIR}/training_performance.png")
    plt.close()
    
    # 2. 碰撞与步数
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    
    # 碰撞
    ax1.plot(episodes, smooth(data["collisions"], 0.95), 'r-')
    ax1.set_ylabel('Collisions')
    ax1.set_title('Collision Count')
    ax1.grid(True, alpha=0.3)
    
    # 步数
    ax2.plot(episodes, smooth(data["steps"], 0.95), 'g-')
    ax2.set_ylabel('Steps')
    ax2.set_xlabel('Episode')
    ax2.set_title('Steps to Finish')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{SAVE_DIR}/safety_efficiency.png")
    plt.close()
    
    print(f"训练数据绘图完成！图像已保存至 {SAVE_DIR}")


def plot_evaluation_curves(data):
    if not data["evaluate_success"]:
        print("无评估数据可绘")
        return

    os.makedirs(SAVE_DIR, exist_ok=True)
    
    evaluate_episodes = data["evaluate_episode"]
    
    # 成功率曲线
    plt.figure(figsize=(10, 5))
    # plt.plot(evaluate_episodes, smooth(data["evaluate_success"]), 'b-', alpha=0.3, label='Real Success Rate')
    plt.plot(evaluate_episodes, smooth(data["evaluate_success"]), 'b-', linewidth=2, label='Smoothed Success Rate')
    plt.xlabel('Evaluation Episode')
    plt.ylabel('Evaluation Success Rate')
    plt.title('Evaluation Success Rate Over Time')
    plt.ylim(0, 1.0)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.savefig(f"{SAVE_DIR}/evaluation_success_rate.png")
    plt.close()

    # 步数曲线
    plt.figure(figsize=(10, 5))
    plt.plot(evaluate_episodes, smooth(data["evaluate_steps"]), 'g-', alpha=0.3, label='Real Eval Steps')
    plt.plot(evaluate_episodes, smooth(data["evaluate_steps"], 0.95), 'g-', linewidth=2, label='Smoothed Eval Steps')    
    plt.xlabel('Evaluation Episode')
    plt.ylabel('Average Steps')
    plt.title('Evaluation Average Steps Over Time')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.savefig(f"{SAVE_DIR}/evaluation_average_steps.png")
    plt.close()
    
    # 奖励曲线
    plt.figure(figsize=(10, 5))
    # plt.plot(evaluate_episodes, smooth(data["evaluate_reward"]), 'm-', alpha=0.3, label='Real Eval Reward')
    plt.plot(evaluate_episodes, smooth(data["evaluate_reward"]), 'm-', linewidth=2, label='Smoothed Eval Reward')
    plt.xlabel('Evaluation Episode')
    plt.ylabel('Average Reward')
    plt.title('Evaluation Average Reward Over Time')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.savefig(f"{SAVE_DIR}/evaluation_average_reward.png")
    plt.close()

    # 碰撞曲线
    collisions = np.array(data["evaluate_collisions"], dtype=float)
    mask = np.isfinite(collisions)
    if mask.any():
        eval_eps_filtered = np.array(evaluate_episodes)[mask]
        collisions_filtered = collisions[mask].tolist()
        plt.figure(figsize=(10, 5))
        plt.plot(eval_eps_filtered, smooth(collisions_filtered), 'r-', linewidth=2, label='Smoothed Eval Collisions')
        plt.xlabel('Evaluation Episode')
        plt.ylabel('Average Collisions')
        plt.title('Evaluation Average Collisions Over Time')
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.savefig(f"{SAVE_DIR}/evaluation_average_collisions.png")
        plt.close()
    
    print(f"评估数据绘图完成！图像已保存至 {SAVE_DIR}")

if __name__ == "__main__":
    data = parse_log(LOG_PATH)
    plot_training_curves(data)
    plot_evaluation_curves(data)