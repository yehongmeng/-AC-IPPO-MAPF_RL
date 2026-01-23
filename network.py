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
    """Actor-Critic 网络，支持可选 GRU 记忆。"""

    def __init__(self, obs_dim, action_dim, hidden_dim):
        super(ActorCritic, self).__init__()

        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim

        self.feature_extractor = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        if config.USE_GRU:
            self.rnn = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        else:
            self.rnn = None

        self.actor = nn.Linear(hidden_dim, action_dim)
        self.critic = nn.Linear(hidden_dim, 1)

        self._initialize_weights()

    def _initialize_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=1.0)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0.0)
        nn.init.orthogonal_(self.actor.weight, gain=0.01)
        nn.init.constant_(self.actor.bias, 0.0)

    def _ensure_seq(self, obs):
        # obs: (B, obs_dim) -> (B, 1, obs_dim)
        if obs.dim() == 2:
            return obs.unsqueeze(1), True
        return obs, False

    def forward(self, obs, hidden_in=None):
        # obs: (B, T, obs_dim)
        obs, squeezed = self._ensure_seq(obs)
        B, T, _ = obs.shape
        feat = self.feature_extractor(obs.view(B * T, -1)).view(B, T, -1)
        if self.rnn is not None:
            rnn_out, hidden_out = self.rnn(feat, hidden_in)
        else:
            rnn_out, hidden_out = feat, None
        logits = self.actor(rnn_out)
        values = self.critic(rnn_out)
        if squeezed:
            logits = logits[:, 0, :]
            values = values[:, 0, :]
            if hidden_out is not None:
                hidden_out = hidden_out.detach()
        else:
            if hidden_out is not None:
                hidden_out = hidden_out.detach()
        return logits, values, hidden_out

    def get_action(self, obs, hidden_in=None, deterministic=False):
        logits, values, hidden_out = self.forward(obs, hidden_in)
        action_probs = F.softmax(logits, dim=-1)
        if deterministic:
            action = torch.argmax(action_probs, dim=-1)
            action_log_prob = None
        else:
            dist = torch.distributions.Categorical(action_probs)
            action = dist.sample()
            action_log_prob = dist.log_prob(action)
        return action, action_log_prob, values, hidden_out

    def evaluate_actions(self, obs, actions, masks, hidden_in=None):
        logits, values, hidden_out = self.forward(obs, hidden_in)
        probs = F.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs)
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()
        values = values.squeeze(-1)
        return log_probs, values, entropy, hidden_out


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
