"""
辅助函数：PPO 算法所需的工具函数
功能：
1. GAE（Generalized Advantage Estimation）计算
2. 经验缓冲区（单步与序列）
3. 数据归一化
"""

import numpy as np
import torch
from config import config


def compute_gae(rewards, values, dones, next_value, gamma=0.99, lam=0.95):
    """
    计算 GAE（广义优势估计）
    
    GAE 是什么？
    - 优势函数 A(s,a) = Q(s,a) - V(s)，表示"这个动作比平均水平好多少"
    - GAE 通过加权 TD 误差来估计优势，平衡偏差和方差
    
    公式：
    δ_t = r_t + γ * V(s_{t+1}) - V(s_t)  ← TD 误差
    A_t = δ_t + (γλ) * δ_{t+1} + (γλ)^2 * δ_{t+2} + ...
    
    参数：
        rewards: numpy array, shape=(T,)，每步的奖励
        values: numpy array, shape=(T,)，每步的状态价值 V(s_t)
        dones: numpy array, shape=(T,)，是否终止（True/False）
        next_value: float，最后一步之后的状态价值 V(s_{T+1})
        gamma: float，折扣因子（默认 0.99）
        lam: float，GAE 参数（默认 0.95）
    
    返回：
        advantages: numpy array, shape=(T,)，每步的优势
        returns: numpy array, shape=(T,)，每步的回报（用于训练 Critic）
    """
    T = len(rewards)
    advantages = np.zeros(T, dtype=np.float32)
    returns = np.zeros(T, dtype=np.float32)
    
    # 从后往前计算（动态规划）
    gae = 0.0
    for t in reversed(range(T)):
        # 计算下一步的价值
        if t == T - 1:
            # 最后一步
            next_v = next_value
        else:
            next_v = values[t + 1]
            
        # 能够mask掉t时刻结束的episode
        non_terminal = 1.0 - dones[t]
        
        # TD 误差：δ_t = r_t + γ * V(s_{t+1}) * (1 - done) - V(s_t)
        # (1 - done) 确保终止状态后的价值为 0
        delta = rewards[t] + gamma * next_v * non_terminal - values[t]
        
        # GAE 递推：A_t = δ_t + (γλ) * (1 - done) * A_{t+1}
        gae = delta + gamma * lam * non_terminal * gae
        advantages[t] = gae
        
        # 回报：R_t = A_t + V(s_t)
        returns[t] = advantages[t] + values[t]
    
    return advantages, returns


def compute_gae_seq(rewards, values, dones, next_value, mask, gamma=0.99, lam=0.95):
    """按序列计算 GAE，支持截断和 padding mask。

    参数：
        rewards: np.ndarray (T,)
        values: np.ndarray (T,)
        dones: np.ndarray (T,) 终止标志
        next_value: float 序列末状态的 bootstrap 价值
        mask: np.ndarray (T,) 1 表示有效，0 表示 padding
    返回：
        advantages, returns: np.ndarray (T,)
    """
    T = len(rewards)
    advantages = np.zeros(T, dtype=np.float32)
    returns = np.zeros(T, dtype=np.float32)
    gae = 0.0
    for t in reversed(range(T)):
        if mask[t] == 0:
            # padding 段不参与
            continue
        next_v = next_value if t == T - 1 else values[t + 1]
        non_terminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_v * non_terminal - values[t]
        gae = delta + gamma * lam * non_terminal * gae
        advantages[t] = gae
        returns[t] = advantages[t] + values[t]
    return advantages, returns


class RolloutBuffer:
    """
    经验缓冲区：存储 rollout 过程中收集的数据
    
    用途：
    - 收集所有 agent 的经验（观测、动作、奖励等）
    - 计算优势函数和回报
    - 提供 mini-batch 训练数据
    """
    
    def __init__(self, buffer_size, num_agents, obs_dim, device='cpu'):
        """
        初始化缓冲区
        
        参数：
            buffer_size: int，缓冲区大小（总步数）
            num_agents: int，智能体数量
            obs_dim: int，观测维度
            device: str，设备（'cpu' 或 'cuda'）
        """
        self.buffer_size = buffer_size
        self.num_agents = num_agents
        self.obs_dim = obs_dim
        self.device = device
        
        # 数据存储（使用 numpy，训练时再转为 torch）
        self.observations = np.zeros((buffer_size, obs_dim), dtype=np.float32)
        self.actions = np.zeros(buffer_size, dtype=np.int64)
        self.rewards = np.zeros(buffer_size, dtype=np.float32)
        self.values = np.zeros(buffer_size, dtype=np.float32)
        self.log_probs = np.zeros(buffer_size, dtype=np.float32)
        self.dones = np.zeros(buffer_size, dtype=np.float32)
        
        # 计算后的数据
        self.advantages = None
        self.returns = None
        
        # 当前索引
        self.ptr = 0
        self.is_full = False
    
    
    def add(self, obs, action, reward, value, log_prob, done):
        """
        添加一步经验
        
        参数：
            obs: numpy array, shape=(obs_dim,)
            action: int
            reward: float
            value: float
            log_prob: float
            done: bool
        """
        self.observations[self.ptr] = obs
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.values[self.ptr] = value
        self.log_probs[self.ptr] = log_prob
        self.dones[self.ptr] = float(done)
        
        self.ptr += 1
        
        # 缓冲区满了
        if self.ptr >= self.buffer_size:
            self.is_full = True
            self.ptr = 0  # 循环覆盖（但通常我们在满后就计算优势并清空）
    
    
    def compute_advantages_and_returns(self, next_values):
        """
        计算所有数据的优势和回报
        针对多智能体数据（交替存储）进行重塑和独立计算
        
        参数：
            next_values: list/array, shape=(num_agents,), 每个agent最后一步之后的价值
        """
        # 使用当前已存储的数据
        size = self.buffer_size if self.is_full else self.ptr
        
        # 计算时间步数
        n_steps = size // self.num_agents
        # 确保只处理完整的时间步
        valid_size = n_steps * self.num_agents
        
        # 重塑数据: (steps, agents)
        rewards_reshaped = self.rewards[:valid_size].reshape(n_steps, self.num_agents)
        values_reshaped = self.values[:valid_size].reshape(n_steps, self.num_agents)
        dones_reshaped = self.dones[:valid_size].reshape(n_steps, self.num_agents)
        
        advantages_reshaped = np.zeros_like(rewards_reshaped)
        returns_reshaped = np.zeros_like(rewards_reshaped)
        
        # 对每个 agent 独立计算 GAE
        for i in range(self.num_agents):
            # 提取单个 agent 的轨迹
            agent_rewards = rewards_reshaped[:, i]
            agent_values = values_reshaped[:, i]
            agent_dones = dones_reshaped[:, i]
            
            # 获取该 agent 的 next_value
            # 如果 next_values 是 0.0 (scalar)，则所有 agent 都用 0
            # 如果是 array/list，取对应索引
            if isinstance(next_values, (int, float)):
                agent_next_val = float(next_values)
            elif next_values is not None:
                agent_next_val = next_values[i]
            else:
                agent_next_val = 0.0
                
            adv, ret = compute_gae(
                rewards=agent_rewards,
                values=agent_values,
                dones=agent_dones,
                next_value=agent_next_val,
                gamma=config.GAMMA,
                lam=config.LAMBDA
            )
            
            advantages_reshaped[:, i] = adv
            returns_reshaped[:, i] = ret
            
        # 展平回一维数组 (保持与 stored data 相同的顺序)
        self.advantages = advantages_reshaped.flatten()
        self.returns = returns_reshaped.flatten()
    
    
    def get_all_data(self):
        """
        获取所有数据（用于训练）
        
        返回：
            dict: 包含所有训练数据的字典（已转为 torch.Tensor）
        """
        size = self.buffer_size if self.is_full else self.ptr
        
        return {
            'observations': torch.FloatTensor(self.observations[:size]).to(self.device),
            'actions': torch.LongTensor(self.actions[:size]).to(self.device),
            'log_probs': torch.FloatTensor(self.log_probs[:size]).to(self.device),
            'advantages': torch.FloatTensor(self.advantages[:size]).to(self.device),
            'returns': torch.FloatTensor(self.returns[:size]).to(self.device),
        }
    
    
    def clear(self):
        """清空缓冲区"""
        self.ptr = 0
        self.is_full = False
        self.advantages = None
        self.returns = None


class RecurrentRolloutBuffer:
    """基于序列的经验缓冲区，适配 RNN/TBPTT。"""

    def __init__(self, traj_len, num_agents, obs_dim, device="cpu"):
        self.traj_len = traj_len
        self.num_agents = num_agents
        self.obs_dim = obs_dim
        self.device = device

        self.sequences = []  # 原始序列
        self.advantages = []
        self.returns = []

    def add_sequence(self, *, obs, actions, rewards, values, log_probs, dones, mask, next_values, hidden_init, seq_len):
        """添加一段长度为 seq_len(<=traj_len) 的序列，已按 traj_len padding。

        维度：
            obs: (traj_len, N, obs_dim)
            actions/log_probs/values/rewards/dones/mask: (traj_len, N)
            next_values: (N,)
            hidden_init: (N, H)
        """
        self.sequences.append({
            "obs": obs.astype(np.float32),
            "actions": actions.astype(np.int64),
            "rewards": rewards.astype(np.float32),
            "values": values.astype(np.float32),
            "log_probs": log_probs.astype(np.float32),
            "dones": dones.astype(np.float32),
            "mask": mask.astype(np.float32),
            "next_values": next_values.astype(np.float32),
            "hidden_init": hidden_init.astype(np.float32),
            "seq_len": seq_len,
        })

    def compute_advantages_and_returns(self):
        self.advantages.clear()
        self.returns.clear()
        for seq in self.sequences:
            adv_chunk = np.zeros((self.traj_len, self.num_agents), dtype=np.float32)
            ret_chunk = np.zeros((self.traj_len, self.num_agents), dtype=np.float32)
            for agent_id in range(self.num_agents):
                rewards = seq["rewards"][:, agent_id]
                values = seq["values"][:, agent_id]
                dones = seq["dones"][:, agent_id]
                mask = seq["mask"][:, agent_id]
                next_v = seq["next_values"][agent_id]
                adv, ret = compute_gae_seq(
                    rewards=rewards,
                    values=values,
                    dones=dones,
                    next_value=next_v,
                    mask=mask,
                    gamma=config.GAMMA,
                    lam=config.LAMBDA,
                )
                adv_chunk[:, agent_id] = adv
                ret_chunk[:, agent_id] = ret
            self.advantages.append(adv_chunk)
            self.returns.append(ret_chunk)

    def get_all_data(self):
        """展平为 (batch=seq×agent, T, ...) 结构。"""
        obs_list, act_list, logp_list = [], [], []
        val_list, mask_list, adv_list, ret_list = [], [], [], []
        hid_list = []
        for seq, adv, ret in zip(self.sequences, self.advantages, self.returns):
            for agent_id in range(self.num_agents):
                obs_list.append(seq["obs"][:, agent_id, :])
                act_list.append(seq["actions"][:, agent_id])
                logp_list.append(seq["log_probs"][:, agent_id])
                val_list.append(seq["values"][:, agent_id])
                mask_list.append(seq["mask"][:, agent_id])
                adv_list.append(adv[:, agent_id])
                ret_list.append(ret[:, agent_id])
                hid_list.append(seq["hidden_init"][agent_id])

        data = {
            "observations": torch.FloatTensor(np.stack(obs_list)).to(self.device),
            "actions": torch.LongTensor(np.stack(act_list)).to(self.device),
            "log_probs": torch.FloatTensor(np.stack(logp_list)).to(self.device),
            "values": torch.FloatTensor(np.stack(val_list)).to(self.device),
            "masks": torch.FloatTensor(np.stack(mask_list)).to(self.device),
            "advantages": torch.FloatTensor(np.stack(adv_list)).to(self.device),
            "returns": torch.FloatTensor(np.stack(ret_list)).to(self.device),
            "hidden_init": torch.FloatTensor(np.stack(hid_list)).to(self.device),
        }
        return data

    def clear(self):
        self.sequences.clear()
        self.advantages.clear()
        self.returns.clear()


def normalize_advantages(advantages):
    """
    归一化优势函数（提高训练稳定性）
    
    为什么要归一化？
    - 优势值的尺度可能变化很大
    - 归一化后，优势的均值为 0，标准差为 1
    - 使得梯度更新更稳定
    
    参数：
        advantages: torch.Tensor，优势
    
    返回：
        normalized_advantages: torch.Tensor，归一化后的优势
    """
    return (advantages - advantages.mean()) / (advantages.std() + 1e-8)


def create_mini_batches(data, batch_size):
    """
    将数据分成 mini-batch
    
    参数：
        data: dict，包含 observations, actions, log_probs, advantages, returns
        batch_size: int，每个 batch 的大小
    
    返回：
        list of dict，每个元素是一个 mini-batch
    """
    # 获取数据大小
    data_size = data['observations'].shape[0]
    
    # 随机打乱索引
    indices = torch.randperm(data_size)
    
    # 分批
    mini_batches = []
    for start_idx in range(0, data_size, batch_size):
        end_idx = min(start_idx + batch_size, data_size)
        batch_indices = indices[start_idx:end_idx]
        
        mini_batch = {
            key: value[batch_indices] for key, value in data.items()
        }
        mini_batches.append(mini_batch)
    
    return mini_batches


def create_mini_batches_seq(data, batch_size):
    """按序列（batch 维）打乱采样，时间维保持完整。"""
    batch = data["observations"].shape[0]
    indices = torch.randperm(batch)
    mini_batches = []
    for start in range(0, batch, batch_size):
        end = min(start + batch_size, batch)
        idx = indices[start:end]
        mb = {k: v[idx] for k, v in data.items()}
        mini_batches.append(mb)
    return mini_batches


# ==================== 测试代码 ====================

if __name__ == "__main__":
    """测试 GAE 计算和 RolloutBuffer"""
    
    print("=" * 60)
    print("测试 GAE 计算")
    print("=" * 60)
    
    # 模拟数据
    T = 10
    rewards = np.array([1.0, 0.5, -0.2, 0.8, 1.5, 0.0, -0.5, 0.3, 0.9, 2.0])
    values = np.array([2.0, 2.1, 1.8, 2.5, 3.0, 2.2, 1.9, 2.4, 3.1, 4.0])
    dones = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 1], dtype=np.float32)
    next_value = 0.0  # 最后一步是终止状态
    
    advantages, returns = compute_gae(rewards, values, dones, next_value)
    
    print(f"奖励: {rewards}")
    print(f"优势: {advantages}")
    print(f"回报: {returns}")
    
    print("\n" + "=" * 60)
    print("测试 RolloutBuffer")
    print("=" * 60)
    
    # 创建缓冲区
    buffer = RolloutBuffer(buffer_size=20, num_agents=10, obs_dim=53)
    
    # 添加一些数据
    for i in range(15):
        obs = np.random.randn(53)
        action = np.random.randint(0, 5)
        reward = np.random.randn()
        value = np.random.randn()
        log_prob = np.random.randn()
        done = (i == 14)
        
        buffer.add(obs, action, reward, value, log_prob, done)
    
    print(f"缓冲区当前大小: {buffer.ptr}")
    
    # 计算优势和回报
    buffer.compute_advantages_and_returns(next_value=0.0)
    
    print(f"优势形状: {buffer.advantages.shape}")
    print(f"回报形状: {buffer.returns.shape}")
    
    # 获取所有数据
    data = buffer.get_all_data()
    print(f"观测形状: {data['observations'].shape}")
    print(f"动作形状: {data['actions'].shape}")
    
    # 测试 mini-batch
    mini_batches = create_mini_batches(data, batch_size=5)
    print(f"\nMini-batch 数量: {len(mini_batches)}")
    print(f"第一个 batch 的观测形状: {mini_batches[0]['observations'].shape}")
    
    print("\n" + "=" * 60)
    print("utils.py 测试通过！✓")
    print("=" * 60)