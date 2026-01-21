"""
神经网络实现：Actor-Critic 网络
功能：
1. Actor 网络：输出动作概率分布
2. Critic 网络：输出状态价值
3. 参数共享：所有 agent 使用同一个网络
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from config import config


class ActorCritic(nn.Module):
    """
    Actor-Critic 网络（参数共享版本）
    
    结构：
    - 共享的特征提取层
    - Actor head：输出动作概率
    - Critic head：输出状态价值
    """
    
    def __init__(self, obs_dim, action_dim, hidden_dim):    # dim——dimension，维度
        """
        初始化网络
        
        参数：
            obs_dim: int, 观测维度（53）
            action_dim: int, 动作维度（5）
            hidden_dim: int, 隐藏层维度（128）
        """

        # 调用父类构造函数，初始化父类中管理参数和计算图的底层结构，super指代父类。
        # ActorCritic：告诉 Python “从谁的父类开始找”；self：告诉 Python “要把找到的方法应用在谁身上”。
        super(ActorCritic, self).__init__()
        
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        
        # ========== 共享特征提取层 ==========
        # 两层全连接网络，提取观测的特征表示
        self.feature_extractor = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),  # 输入层：53 → 128
            nn.ReLU(),                        # 激活函数
            nn.Linear(hidden_dim, hidden_dim), # 隐藏层：128 → 128
            nn.ReLU()
        )
        
        # ========== Actor 网络（策略网络） ==========
        # 输出：每个动作的 logits（未归一化的概率）
        self.actor = nn.Linear(hidden_dim, action_dim)  # 128 → 5
        
        # ========== Critic 网络（价值网络） ==========
        # 输出：单个标量，表示状态价值 V(s)
        self.critic = nn.Linear(hidden_dim, 1)  # 128 → 1
        
        # 初始化网络参数（使用正交初始化，PPO 论文推荐）
        self._initialize_weights()
    
    
    def _initialize_weights(self):
        """
        初始化网络参数
        
        为什么用正交初始化？
        - 帮助梯度在深层网络中更好地传播
        - PPO 原论文使用的初始化方法
        - 实践中比随机初始化效果更稳定
        """
        for module in self.modules():
            if isinstance(module, nn.Linear):
                # 正交初始化权重
                nn.init.orthogonal_(module.weight, gain=1.0)
                # 偏置初始化为 0
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0.0)
        
        # Actor 输出层使用较小的初始化（0.01），让初始策略接近均匀分布
        nn.init.orthogonal_(self.actor.weight, gain=0.01)
        nn.init.constant_(self.actor.bias, 0.0)
    
    
    def forward(self, obs):
        """
        前向传播
        
        参数：
            obs: torch.Tensor, shape=(batch_size, obs_dim)
                 观测输入
        
        返回：
            action_logits: torch.Tensor, shape=(batch_size, action_dim)
                          每个动作的 logits（未归一化）
            value: torch.Tensor, shape=(batch_size, 1)
                   状态价值 V(s)
        """
        # 1. 提取特征
        features = self.feature_extractor(obs)  # (batch_size, hidden_dim)
        
        # 2. Actor 输出：动作 logits
        action_logits = self.actor(features)    # (batch_size, action_dim)
        
        # 3. Critic 输出：状态价值
        value = self.critic(features)            # (batch_size, 1)
        
        return action_logits, value
    
    
    def get_action(self, obs, deterministic=False):
        """
        根据观测选择动作（用于推理）
        
        参数：
            obs: torch.Tensor, shape=(batch_size, obs_dim)
                 观测输入
            deterministic: bool, 是否使用确定性策略
                          True: 选择概率最大的动作（推理时用）
                          False: 从概率分布中采样（训练时用）
        
        返回：
            action: torch.Tensor, shape=(batch_size,)
                   选择的动作
            action_log_prob: torch.Tensor, shape=(batch_size,)
                            动作的对数概率（训练时需要）
            value: torch.Tensor, shape=(batch_size, 1)
                   状态价值
        """
        # 前向传播
        action_logits, value = self.forward(obs)  # logits: (batch_size, 5)
        
        # 将 logits 转换为概率分布
        action_probs = F.softmax(action_logits, dim=-1)  # (batch_size, 5)
        
        if deterministic:
            # 确定性策略：选择概率最大的动作（当模型训练好后，评估模型时使用）evaluate.py 中用到
            action = torch.argmax(action_probs, dim=-1)  # (batch_size,)
            action_log_prob = None  # 推理时不需要计算对数概率
        else:
            # 随机策略：从分布中采样（训练时用）train.py 中用到
            dist = torch.distributions.Categorical(action_probs)
            action = dist.sample()  # (batch_size,)
            action_log_prob = dist.log_prob(action)  # (batch_size,)
        
        return action, action_log_prob, value
    
    
    def evaluate_actions(self, obs, actions):
        """
        评估给定观测和动作的价值（用于训练时计算损失）
        
        这个函数在 PPO 更新时使用：
        - 需要重新计算旧动作的对数概率（用于 importance sampling）
        - 需要计算状态价值（用于计算优势函数）
        - 需要计算策略熵（用于鼓励探索）
        
        参数：
            obs: torch.Tensor, shape=(batch_size, obs_dim)
                 观测
            actions: torch.Tensor, shape=(batch_size,)
                    已执行的动作
        
        返回：
            action_log_probs: torch.Tensor, shape=(batch_size,)
                             动作的对数概率
            values: torch.Tensor, shape=(batch_size, 1)
                   状态价值
            entropy: torch.Tensor, shape=(batch_size,)
                    策略的熵（衡量随机性）
        """
        # 前向传播
        action_logits, values = self.forward(obs)
        
        # 转换为概率分布
        action_probs = F.softmax(action_logits, dim=-1)
        dist = torch.distributions.Categorical(action_probs)
        
        # 计算给定动作的对数概率
        action_log_probs = dist.log_prob(actions)
        
        # 计算策略熵（熵越大，策略越随机，探索性越强）
        # 熵的定义：H = -Σ p(a) * log(p(a))
        entropy = dist.entropy()
        
        return action_log_probs, values, entropy


# ==================== 辅助函数 ====================

def count_parameters(model):
    """
    统计模型参数数量
    
    参数：
        model: nn.Module, 神经网络模型
    
    返回：
        int: 可训练参数的总数量
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_model(model, path):
    """
    保存模型参数
    
    参数：
        model: nn.Module, 要保存的模型
        path: str, 保存路径（如 'models/ippo_model.pth'）
    """
    torch.save({
        'model_state_dict': model.state_dict(),
        'obs_dim': model.obs_dim,
        'action_dim': model.action_dim,
        'hidden_dim': model.hidden_dim
    }, path)
    print(f"模型已保存到: {path}")


def load_model(path, device='cuda'):
    """
    加载模型参数
    
    参数：
        path: str, 模型文件路径
        device: str, 设备（'cpu' 或 'cuda'）
    
    返回：
        model: ActorCritic, 加载好参数的模型
    """
    checkpoint = torch.load(path, map_location=device)
    
    # 创建模型
    model = ActorCritic(
        obs_dim=checkpoint['obs_dim'],
        action_dim=checkpoint['action_dim'],
        hidden_dim=checkpoint['hidden_dim']
    )
    
    # 加载参数
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()  # 设置为评估模式
    
    print(f"模型已从 {path} 加载")
    return model


# ==================== 测试代码 ====================

if __name__ == "__main__":
    """测试网络是否正常工作"""
    
    # 创建网络
    model = ActorCritic(
        obs_dim=config.OBS_DIM,      # 53
        action_dim=config.NUM_ACTIONS, # 5
        hidden_dim=config.HIDDEN_DIM   # 128
    )
    
    print("=" * 60)
    print("网络结构:")
    print(model)
    print("=" * 60)
    
    # 统计参数量
    num_params = count_parameters(model)
    print(f"\n可训练参数数量: {num_params:,}")
    
    # 测试前向传播
    batch_size = 10  # 模拟 10 个 agent 的观测
    dummy_obs = torch.randn(batch_size, config.OBS_DIM)
    
    print(f"\n输入形状: {dummy_obs.shape}")
    
    # 前向传播
    action_logits, values = model(dummy_obs)
    print(f"动作 logits 形状: {action_logits.shape}")  # (10, 5)
    print(f"状态价值形状: {values.shape}")              # (10, 1)
    
    # 测试动作选择
    actions, log_probs, values = model.get_action(dummy_obs, deterministic=False)
    print(f"\n选择的动作: {actions}")
    print(f"动作对数概率: {log_probs}")
    
    # 测试动作评估
    log_probs, values, entropy = model.evaluate_actions(dummy_obs, actions)
    print(f"\n重新评估的对数概率: {log_probs}")
    print(f"策略熵: {entropy.mean().item():.4f}")
    
    print("\n" + "=" * 60)
    print("网络测试通过！✓")
    print("=" * 60)
