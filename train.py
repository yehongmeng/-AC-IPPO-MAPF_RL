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
        
        # 创建保存目录
        os.makedirs(config.MODEL_SAVE_PATH, exist_ok=True)
        os.makedirs(config.LOG_SAVE_PATH, exist_ok=True)
        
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
        # 重置环境
        obs = self.env.reset()
        
        episode_reward = 0.0
        episode_steps = 0
        total_collisions = 0
        
        done = False
        
        while not done:
            # 选择动作
            actions, log_probs, values = self.agent.select_action(obs, deterministic=False)
            
            # 执行动作
            next_obs, rewards, dones, info = self.env.step(actions)
            
            # 存储经验（每个 agent 分别存储）
            for i in range(config.NUM_AGENTS):
                self.agent.store_transition(
                    obs=obs[i],
                    action=actions[i],
                    reward=rewards[i],
                    value=values[i],
                    log_prob=log_probs[i],
                    done=dones[i]
                )
            
            # 更新状态
            obs = next_obs
            episode_reward += np.mean(rewards)  # 平均奖励
            episode_steps += 1
            total_collisions += info['collision_count']
            self.total_steps += 1
            
            # 检查是否所有 agent 都结束
            done = all(dones)
            
            # 检查是否达到最大步数
            if episode_steps >= config.MAX_EPISODE_STEPS:
                done = True
            
            # 如果缓冲区满了，执行更新
            if self.agent.buffer.ptr >= config.ROLLOUT_STEPS or done:
                # 计算 next_values
                if done:
                    next_values = np.zeros(config.NUM_AGENTS)
                else:
                    # 使用 next_obs 计算价值
                    _, _, next_values = self.agent.select_action(next_obs)
                
                update_stats = self.agent.update(next_values)
                
                # 只在第一次更新时记录（避免日志过多）
                if episode_steps == 1 or done:
                    pass  # 稍后统一记录
        
        # Episode 结束统计
        success_rate = info['agents_reached'] / config.NUM_AGENTS
        
        episode_stats = {
            'episode': self.episode_count,
            'steps': episode_steps,
            'reward': episode_reward,
            'success_rate': success_rate,
            'collisions': total_collisions,
            'agents_reached': info['agents_reached']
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
            
            # 定期评估
            if (episode + 1) % config.EVAL_INTERVAL == 0:
                eval_stats = self.evaluate(num_episodes=10)
                
                eval_message = (
                    f">>> 评估 (Episode {episode + 1}) | "
                    f"成功率: {eval_stats['success_rate']:.2f} | "
                    f"平均步数: {eval_stats['avg_steps']:.1f} | "
                    f"平均奖励: {eval_stats['avg_reward']:.2f}"
                )
                self._write_log(eval_message)
                
                # 保存最佳模型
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
        
        for _ in range(num_episodes):
            obs = self.env.reset()
            episode_steps = 0
            done = False
            
            while not done:
                # 使用确定性策略（贪婪选择）
                actions, _, _ = self.agent.select_action(obs, deterministic=True)
                obs, rewards, dones, info = self.env.step(actions)
                
                total_reward += np.mean(rewards)
                episode_steps += 1
                done = all(dones)
                
                if episode_steps >= config.MAX_EPISODE_STEPS:
                    break
            
            total_steps += episode_steps
            total_success += info['agents_reached']
        
        eval_stats = {
            'avg_reward': total_reward / num_episodes,
            'avg_steps': total_steps / num_episodes,
            'success_rate': total_success / (num_episodes * config.NUM_AGENTS)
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