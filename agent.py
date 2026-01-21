"""
IPPO Agent 实现：Independent PPO 算法
功能：
1. 经验收集（rollout）
2. PPO 策略更新
3. 模型保存和加载
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from network import ActorCritic
from utils import RolloutBuffer, normalize_advantages, create_mini_batches
from config import config


class IPPOAgent:
    """
    Independent PPO Agent
    
    核心思想：
    - 所有 agent 共享同一个策略网络（参数共享）
    - 每个 agent 独立与环境交互，收集经验
    - 将所有经验混合在一起，更新共享的策略
    """
    
    def __init__(self, obs_dim, action_dim, device='cuda'):
        """
        初始化 IPPO Agent
        
        参数：
            obs_dim: int，观测维度
            action_dim: int，动作维度
            device: str，设备（'cpu' 或 'cuda'）
        """
        self.device = device
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        
        # 创建 Actor-Critic 网络
        self.policy = ActorCritic(
            obs_dim=obs_dim,
            action_dim=action_dim,
            hidden_dim=config.HIDDEN_DIM
        ).to(device)
        
        # 优化器（Adam）
        self.optimizer = optim.Adam(
            self.policy.parameters(),
            lr=config.LEARNING_RATE
        )
        
        # 经验缓冲区
        self.buffer = RolloutBuffer(
            buffer_size=config.ROLLOUT_STEPS,
            num_agents=config.NUM_AGENTS,
            obs_dim=obs_dim,
            device=device
        )
        
        # 训练统计
        self.update_count = 0
    
    
    def select_action(self, obs, deterministic=False):
        """
        选择动作（用于与环境交互）
        
        参数：
            obs: numpy array or list of arrays，观测
            deterministic: bool，是否使用确定性策略
        
        返回：
            actions: list of int，每个 agent 的动作
            log_probs: list of float，每个动作的对数概率
            values: list of float，每个状态的价值
        """
        # 将 numpy 转为 tensor
        if isinstance(obs, list):
            obs = np.array(obs)
        obs_tensor = torch.FloatTensor(obs).to(self.device)
        
        # 前向传播（不计算梯度）
        with torch.no_grad():
            actions, log_probs, values = self.policy.get_action(obs_tensor, deterministic)
        
        # 转回 numpy
        actions = actions.cpu().numpy()
        if log_probs is not None:
            log_probs = log_probs.cpu().numpy()
        values = values.cpu().numpy().squeeze()
        
        return actions, log_probs, values
    
    
    def store_transition(self, obs, action, reward, value, log_prob, done):
        """
        存储一步转移到缓冲区
        
        参数：
            obs: numpy array，观测
            action: int，动作
            reward: float，奖励
            value: float，状态价值
            log_prob: float，动作对数概率
            done: bool，是否终止
        """
        self.buffer.add(obs, action, reward, value, log_prob, done)
    
    
    def update(self, next_value=0.0):
        """
        PPO 策略更新
        
        流程：
        1. 计算优势和回报
        2. 分成 mini-batch
        3. 对每个 batch 进行多轮更新
        4. 计算 PPO 损失（actor loss + critic loss + entropy loss）
        
        参数：
            next_value: float，最后一步之后的状态价值（用于 GAE 计算） 
        
        返回：
            stats: dict，训练统计信息
        """
        # ========== 1. 准备数据 ==========
        
        # 计算优势和回报
        self.buffer.compute_advantages_and_returns(next_value)
        
        # 获取所有数据
        data = self.buffer.get_all_data()
        
        # 归一化优势（提高训练稳定性）
        data['advantages'] = normalize_advantages(data['advantages'])
        
        # ========== 2. 多轮更新 ==========
        
        total_actor_loss = 0.0
        total_critic_loss = 0.0
        total_entropy = 0.0
        total_batches = 0
        
        for epoch in range(config.EPOCHS_PER_UPDATE):
            # 创建 mini-batch
            mini_batches = create_mini_batches(data, config.BATCH_SIZE)
            
            for batch in mini_batches:
                # 提取 batch 数据
                obs = batch['observations']
                actions = batch['actions']
                old_log_probs = batch['log_probs']
                advantages = batch['advantages']
                returns = batch['returns']
                
                # ========== 3. 计算损失 ==========
                
                # 重新评估动作（获取新的 log_probs, values, entropy）
                new_log_probs, values, entropy = self.policy.evaluate_actions(obs, actions)
                
                # --- Actor Loss（PPO clip loss）---
                # 计算重要性采样比率：ratio = π_new / π_old
                ratio = torch.exp(new_log_probs - old_log_probs)
                
                # PPO clip：限制策略更新幅度
                # L^CLIP = min(r * A, clip(r, 1-ε, 1+ε) * A)
                surr1 = ratio * advantages
                surr2 = torch.clamp(ratio, 1.0 - config.CLIP_EPSILON, 1.0 + config.CLIP_EPSILON) * advantages
                actor_loss = -torch.min(surr1, surr2).mean()
                
                # --- Critic Loss（均方误差）---
                # V(s) 应该接近真实回报 R
                values = values.squeeze()
                critic_loss = nn.functional.mse_loss(values, returns)
                
                # --- Entropy Loss（鼓励探索）---
                # 熵越大，策略越随机
                entropy_loss = -entropy.mean()
                
                # --- 总损失 ---
                # 加权组合三项损失
                loss = actor_loss + 0.5 * critic_loss + 0.01 * entropy_loss
                
                # ========== 4. 反向传播和更新 ==========
                
                self.optimizer.zero_grad()
                loss.backward()
                
                # 梯度裁剪（防止梯度爆炸）
                nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=0.5)
                
                self.optimizer.step()
                
                # 统计
                total_actor_loss += actor_loss.item()
                total_critic_loss += critic_loss.item()
                total_entropy += entropy.mean().item()
                total_batches += 1
        
        # ========== 5. 清空缓冲区 ==========
        self.buffer.clear()
        
        # ========== 6. 更新计数 ==========
        self.update_count += 1
        
        # ========== 7. 返回统计信息 ==========
        stats = {
            'actor_loss': total_actor_loss / total_batches,
            'critic_loss': total_critic_loss / total_batches,
            'entropy': total_entropy / total_batches,
            'update_count': self.update_count
        }
        
        return stats
    
    
    def save(self, path):
        """
        保存模型
        
        参数：
            path: str，保存路径
        """
        torch.save({
            'policy_state_dict': self.policy.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'update_count': self.update_count,
            'obs_dim': self.obs_dim,
            'action_dim': self.action_dim
        }, path)
        print(f"模型已保存到: {path}")
    
    
    def load(self, path):
        """
        加载模型
        
        参数：
            path: str，模型路径
        """
        checkpoint = torch.load(path, map_location=self.device)
        self.policy.load_state_dict(checkpoint['policy_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.update_count = checkpoint['update_count']
        print(f"模型已从 {path} 加载（更新次数: {self.update_count}）")


# ==================== 测试代码 ====================

if __name__ == "__main__":
    """测试 IPPO Agent"""
    
    print("=" * 60)
    print("测试 IPPO Agent")
    print("=" * 60)
    
    # 创建 agent
    agent = IPPOAgent(
        obs_dim=config.OBS_DIM,
        action_dim=config.NUM_ACTIONS,
        device='cpu'
    )
    
    print(f"观测维度: {agent.obs_dim}")
    print(f"动作维度: {agent.action_dim}")
    
    # 模拟收集经验
    print("\n模拟收集经验...")
    for step in range(50):
        # 随机观测
        obs = [np.random.randn(config.OBS_DIM) for _ in range(config.NUM_AGENTS)]
        
        # 选择动作
        actions, log_probs, values = agent.select_action(obs, deterministic=False)
        
        # 模拟奖励
        rewards = np.random.randn(config.NUM_AGENTS)
        dones = [False] * config.NUM_AGENTS
        
        # 存储经验（每个 agent 的经验分别存储）
        for i in range(config.NUM_AGENTS):
            agent.store_transition(
                obs=obs[i],
                action=actions[i],
                reward=rewards[i],
                value=values[i],
                log_prob=log_probs[i],
                done=dones[i]
            )
    
    print(f"缓冲区大小: {agent.buffer.ptr}")
    
    # 执行一次更新
    print("\n执行 PPO 更新...")
    stats = agent.update()
    
    print(f"Actor Loss: {stats['actor_loss']:.4f}")
    print(f"Critic Loss: {stats['critic_loss']:.4f}")
    print(f"Entropy: {stats['entropy']:.4f}")
    
    # 测试保存和加载
    print("\n测试模型保存和加载...")
    import os
    os.makedirs('models', exist_ok=True)
    agent.save('models/test_ippo.pth')
    
    # 创建新 agent 并加载
    agent2 = IPPOAgent(
        obs_dim=config.OBS_DIM,
        action_dim=config.NUM_ACTIONS,
        device='cpu'
    )
    agent2.load('models/test_ippo.pth')
    
    print("\n" + "=" * 60)
    print("agent.py 测试通过！✓")
    print("=" * 60)

"""
PPO 算法核心概念解释

什么是 PPO Clip

PPO 的核心思想是**限制策略更新的幅度**，防止新策略与旧策略差异过大。

**公式**：
```
ratio = π_new(a|s) / π_old(a|s)
L^CLIP = min(ratio * A, clip(ratio, 1-ε, 1+ε) * A)
"""