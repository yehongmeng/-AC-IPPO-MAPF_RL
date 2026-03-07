"""
训练脚本：IPPO 算法训练主循环
功能：
1. 环境与 agent 交互
2. 收集经验并更新策略
3. 记录训练日志
4. 定期保存模型
"""

import os
import time
import numpy as np
import torch
from environment import MARLPathfindingEnv
from agent import IPPOAgent
from config import config


class Trainer:
    """训练器类：管理整个训练流程"""
    
    def __init__(self, device='cpu'):
        """
        初始化训练器
        
        参数：
            device: str，设备（'cpu' 或 'cuda'）
        """
        self.device = device
        
        # 创建环境
        self.env = MARLPathfindingEnv()
        
        # 创建 agent
        self.agent = IPPOAgent(
            obs_dim=config.OBS_DIM,
            action_dim=config.NUM_ACTIONS,
            device=device
        )
        
        # 训练统计
        self.episode_count = 0
        self.total_steps = 0
        self.best_success_rate = 0.0
        
        # 日志文件
        self.log_file = open(os.path.join(config.LOG_SAVE_PATH, 'training_log.txt'), 'w')
        self._write_log("=" * 80)
        self._write_log("IPPO 训练开始")
        self._write_log(f"设备: {device}")
        self._write_log(f"地图大小: {config.MAP_SIZE} × {config.MAP_SIZE}")
        self._write_log(f"智能体数量: {config.NUM_AGENTS}")
        self._write_log(f"障碍物数量: {config.NUM_OBSTACLES}")
        self._write_log("=" * 80)
    
    
    def _write_log(self, message):
        """
        写入日志
        
        参数：
            message: str，日志信息
        """
        print(message)
        self.log_file.write(message + '\n')
        self.log_file.flush()
    
    
    def run_episode(self):
        """
        运行一个完整的 episode
        
        返回：
            episode_stats: dict，episode 统计信息
        """
        obs = self.env.reset()
        episode_reward = 0.0
        episode_steps = 0
        total_collisions = 0

        hidden = np.zeros((config.NUM_AGENTS, config.HIDDEN_DIM), dtype=np.float32) if config.USE_GRU else None

        # 序列缓存
        traj_len = config.TRAJ_LEN
        reset_chunk = lambda: (
            np.zeros((traj_len, config.NUM_AGENTS, config.OBS_DIM), dtype=np.float32),
            np.zeros((traj_len, config.NUM_AGENTS), dtype=np.int64),
            np.zeros((traj_len, config.NUM_AGENTS), dtype=np.float32),
            np.zeros((traj_len, config.NUM_AGENTS), dtype=np.float32),
            np.zeros((traj_len, config.NUM_AGENTS), dtype=np.float32),
            np.zeros((traj_len, config.NUM_AGENTS), dtype=np.float32),
            np.zeros((traj_len, config.NUM_AGENTS), dtype=np.float32),
        )
        chunk_obs, chunk_actions, chunk_rewards, chunk_values, chunk_log_probs, chunk_dones, chunk_mask = reset_chunk()
        chunk_ptr = 0
        hidden_chunk_start = hidden.copy() if hidden is not None else None

        done = False
        while not done:
            actions, log_probs, values, next_hidden, policy_obs = self.agent.select_action(
                obs, hidden, deterministic=False
            )
            next_obs, rewards, dones, info = self.env.step(actions)

            chunk_obs[chunk_ptr] = np.array(policy_obs)
            chunk_actions[chunk_ptr] = actions
            chunk_rewards[chunk_ptr] = rewards
            chunk_values[chunk_ptr] = values
            chunk_log_probs[chunk_ptr] = log_probs if log_probs is not None else 0.0
            chunk_dones[chunk_ptr] = dones
            chunk_mask[chunk_ptr] = 1.0

            if config.USE_GRU and next_hidden is not None:
                for i, d in enumerate(dones):
                    if d:
                        next_hidden[i] = 0.0
            hidden = next_hidden if next_hidden is not None else hidden

            obs = next_obs
            episode_reward += np.mean(rewards)
            episode_steps += 1
            total_collisions += info['collision_count']
            self.total_steps += 1

            done = all(dones) or episode_steps >= config.MAX_EPISODE_STEPS
            chunk_ptr += 1

            def flush_chunk():
                nonlocal chunk_obs, chunk_actions, chunk_rewards, chunk_values, chunk_log_probs, chunk_dones, chunk_mask, chunk_ptr, hidden_chunk_start
                seq_len = chunk_ptr
                # padding 已经是零
                if done:
                    next_values = np.zeros(config.NUM_AGENTS, dtype=np.float32)
                else:
                    next_values = self.agent.evaluate_value(obs, hidden)
                self.agent.store_sequence(
                    obs=chunk_obs,
                    actions=chunk_actions,
                    rewards=chunk_rewards,
                    values=chunk_values,
                    log_probs=chunk_log_probs,
                    dones=chunk_dones,
                    mask=chunk_mask,
                    next_values=next_values,
                    hidden_init=hidden_chunk_start if hidden_chunk_start is not None else np.zeros((config.NUM_AGENTS, config.HIDDEN_DIM), dtype=np.float32),
                    seq_len=seq_len,
                )
                # reset
                chunk_obs, chunk_actions, chunk_rewards, chunk_values, chunk_log_probs, chunk_dones, chunk_mask = reset_chunk()
                chunk_ptr = 0
                hidden_chunk_start = hidden.copy() if hidden is not None else None

            if chunk_ptr >= traj_len or done:
                flush_chunk()
        
        # Episode 结束统计
        success_rate = info['agents_reached'] / config.NUM_AGENTS

        episode_stats = {
            'episode': self.episode_count,
            'steps': episode_steps,
            'reward': episode_reward,
            'success_rate': success_rate,
            'collisions': total_collisions,
            'agents_reached': info['agents_reached'],
        }

        return episode_stats
    
    
    def train(self, num_episodes=None):
        """
        主训练循环
        
        参数：
            num_episodes: int，训练回合数（默认使用 config 中的设置）
        """
        if num_episodes is None:
            num_episodes = config.NUM_EPISODES
        
        start_time = time.time()
        
        # 用于计算移动平均
        recent_rewards = []
        recent_success_rates = []
        window_size = 100  # 计算最近 100 个 episode 的平均值
        
        for episode in range(num_episodes):
            self.episode_count = episode + 1
            
            # 运行一个 episode
            stats = self.run_episode()
            
            # 记录统计信息
            recent_rewards.append(stats['reward'])
            recent_success_rates.append(stats['success_rate'])
            
            # 保持窗口大小
            if len(recent_rewards) > window_size:
                recent_rewards.pop(0)
                recent_success_rates.pop(0)
            
            # 计算移动平均
            avg_reward = np.mean(recent_rewards)
            avg_success_rate = np.mean(recent_success_rates)
            
            # 定期打印日志
            if (episode + 1) % 10 == 0:
                elapsed_time = time.time() - start_time
                
                log_message = (
                    f"Episode {episode + 1}/{num_episodes} | "
                    f"Steps: {stats['steps']:3d} | "
                    f"Reward: {stats['reward']:7.2f} | "
                    f"Success: {stats['success_rate']:.2f} ({stats['agents_reached']}/{config.NUM_AGENTS}) | "
                    f"Collisions: {stats['collisions']:3d} | "
                    f"Avg Reward(100): {avg_reward:7.2f} | "
                    f"Avg Success(100): {avg_success_rate:.2f} | "
                    f"Time: {elapsed_time:.1f}s"
                )
                self._write_log(log_message)
            
            # 一次 episode 后执行一次更新（序列已收集）
            update_stats = self.agent.update()

            # 定期评估
            if (episode + 1) % config.EVAL_INTERVAL == 0:
                eval_stats = self.evaluate(num_episodes=10)

                eval_message = (
                    f">>> 评估 (Episode {episode + 1}) | "
                    f"成功率: {eval_stats['success_rate']:.2f} | "
                    f"平均步数: {eval_stats['avg_steps']:.1f} | "
                    f"平均奖励: {eval_stats['avg_reward']:.2f} | "
                    f"平均碰撞: {eval_stats['avg_collisions']:.1f}"
                )
                self._write_log(eval_message)

                if eval_stats['success_rate'] > self.best_success_rate:
                    self.best_success_rate = eval_stats['success_rate']
                    best_model_path = os.path.join(config.MODEL_SAVE_PATH, 'best_model.pth')
                    self.agent.save(best_model_path)
                    self._write_log(f">>> 保存最佳模型！成功率: {self.best_success_rate:.2f}")
            
            # 定期保存检查点
            if (episode + 1) % config.SAVE_INTERVAL == 0:
                checkpoint_path = os.path.join(
                    config.MODEL_SAVE_PATH, 
                    f'checkpoint_ep{episode + 1}.pth'
                )
                self.agent.save(checkpoint_path)
        
        # 训练结束
        total_time = time.time() - start_time
        self._write_log("=" * 80)
        self._write_log(f"训练完成！总用时: {total_time:.1f}s ({total_time/60:.1f}分钟)")
        self._write_log(f"最佳成功率: {self.best_success_rate:.2f}")
        
        # 保存最终模型
        final_model_path = os.path.join(config.MODEL_SAVE_PATH, 'final_model.pth')
        self.agent.save(final_model_path)
        
        self.log_file.close()
    
    
    def evaluate(self, num_episodes=10):
        """
        评估当前策略
        
        参数：
            num_episodes: int，评估的回合数
        
        返回：
            eval_stats: dict，评估统计信息
        """
        total_reward = 0.0
        total_steps = 0
        total_success = 0
        total_collisions = 0
        
        for _ in range(num_episodes):
            obs = self.env.reset()
            episode_steps = 0
            done = False
            hidden = np.zeros((config.NUM_AGENTS, config.HIDDEN_DIM), dtype=np.float32) if config.USE_GRU else None
            episode_collisions = 0
            
            while not done:
                # 使用确定性策略（贪婪选择）
                actions, _, _, next_hidden, _ = self.agent.select_action(obs, hidden, deterministic=True)
                obs, rewards, dones, info = self.env.step(actions)
                if config.USE_GRU and next_hidden is not None:
                    for i, d in enumerate(dones):
                        if d:
                            next_hidden[i] = 0.0
                hidden = next_hidden if next_hidden is not None else hidden
                
                total_reward += np.mean(rewards)
                episode_collisions += info['collision_count']
                episode_steps += 1
                done = all(dones)
                
                if episode_steps >= config.MAX_EPISODE_STEPS:
                    break
            
            total_steps += episode_steps
            total_success += info['agents_reached']
            total_collisions += episode_collisions
        
        eval_stats = {
            'avg_reward': total_reward / num_episodes,
            'avg_steps': total_steps / num_episodes,
            'success_rate': total_success / (num_episodes * config.NUM_AGENTS),
            'avg_collisions': total_collisions / num_episodes,
        }
        
        return eval_stats


# ==================== 主函数 ====================

def main():
    """主函数：启动训练"""
    
    # 检查是否有 GPU
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device}")
    
    # 创建训练器
    trainer = Trainer(device=device)
    
    # 开始训练
    trainer.train()
    
    print("\n训练完成！")
    print(f"模型保存在: {config.MODEL_SAVE_PATH}")
    print(f"日志保存在: {config.LOG_SAVE_PATH}")


if __name__ == "__main__":
    main()


"""

训练流程图解

让我用文字描述一下训练的完整流程：
for each episode:
    ├─ 重置环境 → 获取初始观测
    │
    ├─ while not done:
    │   ├─ Agent 选择动作（从策略网络采样）
    │   ├─ 环境执行动作 → 获取奖励和新观测
    │   ├─ 存储经验到 buffer
    │   └─ 如果 buffer 满 → PPO 更新
    │
    ├─ Episode 结束，统计信息
    │
    ├─ 每 10 个 episode → 打印日志
    ├─ 每 50 个 episode → 评估性能
    └─ 每 100 个 episode → 保存检查点
    ↓
训练结束 → 保存最终模型

"""


"""
training_log 里的每条 “Episode X/Y …” 记录的是单个 episode 的统计（不是 10 条合并，也不是 10 个 episode 的汇总）。流程在 train.py：
每个 episode：环境 reset，10 个 agent 同时起跑，步长上限 200；若全部到达或超时则 episode 结束。

Steps = 该 episode 实际走了多少环境步（上限 200），不是人均步数、也不是 10 人步数总和。
如果最后一个agent在steps=50时到达目的地，这个episode的steps数就是50；如果在steps=200时还没到达或刚刚到达，这个episode的steps就是200

Success = 成功率 = 该 episode 到达目标的 agent 数 / 10。
Reward = 将每步的 “10 个 agent 的平均奖励” 做时间累加得到的总和；即 ∑_t mean(reward_i,t)。因此它是“时间和、空间均值”的混合指标。
Collisions = 将每步的 collision_count（当步发生碰撞的 agent 数目）做时间累加，得到本 episode 的总碰撞数（不是平均）。
日志每 10 个 episode 打印一次，但每行代表最近一次 episode 的指标，而不是 10 集的均值/和。
训练策略：deterministic=False，从 Categorical 采样，带探索性。
示例行 “Episode 4910/5000 | Steps: 169 | Reward: 17.73 | Success: 1.00 (10/10) | Collisions: 18 | …”：

表示第 4910 个 episode 的统计。
Steps=169：这一集环境共推进了 169 步。
Reward=17.73：这一集所有步的“均值奖励”累加和。
Success=1.00 (10/10)：10 人全到。
Collisions=18：这一集所有步里被计数的碰撞总次数之和。
策略是带采样的训练策略。
评估日志 “>>> 评估 (Episode 5000) | 成功率: 0.78 | 平均步数: 200.0 | 平均奖励: 13.81”：
评估时策略是确定性的（deterministic=True，选概率最大的动作），定义见 evaluate.py 和训练器内的 evaluate()。
触发时刻：“Episode 5000” 表示训练到第 5000 集后，用当时的策略去跑若干评估 episode（训练脚本里默认 10 集；evaluate.py 里可配置）。
“平均步数: 200.0” = 评估批次内，各 episode 的环境步数取平均（不是人均；是每集总步数的均值）。值为 200 说明多半集数跑满上限。
“平均奖励: 13.81” = 评估批次内，各 episode 的“episode 奖励”取平均；每个 episode 的奖励定义同训练：时间累加的 per-step 平均奖励。
plot_curve.py 中数据来源/口径（解析自 training_log 和评估 log）：
data["episode"]：每条训练日志对应的 episode 序号。
data["reward"]：该 episode 的总奖励（时间累加的 per-step 平均奖励），直接取日志里的 “Reward”。
data["success"]：该 episode 的成功率（到达数/10）。
data["collisions"]：该 episode 的碰撞总次数（时间累加的 collision_count）。
data["steps"]：该 episode 的总环境步数（≤200）。
data["avg_reward_100"] / data["avg_success_100"]：占位字段，当前解析代码未填（正则也未取）。
data["evaluate_episode"]：评估触发时刻的训练 episode 序号（如 5000）。
data["evaluate_steps"]：评估批次内，episode 步数的均值（环境步数）。
data["evaluate_success"]：评估批次内，成功率均值。
data["evaluate_reward"]：评估批次内，episode 奖励均值。
作图时的含义（见 plot_curve.py）：

奖励曲线：data["reward"]（每集的总奖励，如上定义），做平滑后按 episode 序号绘制。
成功率曲线：data["success"]（每集成功率），横轴为对应 episode 序号。
碰撞曲线：data["collisions"]（每集碰撞总次数）。
步数曲线：data["steps"]（每集环境步数）。
评估步数曲线：data["evaluate_steps"]（评估批次内的 episode 步数均值）。
评估奖励曲线：data["evaluate_reward"]（评估批次内的 episode 奖励均值）。
如需更精细口径（例如区分“人均” vs “集均”），训练日志写入的地方在 train.py，评估日志写入在 train.py 的 evaluate() 与 evaluate.py。

GPT-5.1-Codex-Max • 1x
"""