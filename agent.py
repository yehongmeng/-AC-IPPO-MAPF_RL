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
from communication import CommunicationManager
from utils import (
    RecurrentRolloutBuffer,
    normalize_advantages,
    create_mini_batches_seq,
)
from config import config


class IPPOAgent:
    """Independent PPO Agent，加入序列化与记忆。"""

    def __init__(self, obs_dim, action_dim, device="cuda"):
        self.device = device
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.communication_manager = CommunicationManager()

        self.policy = ActorCritic(
            obs_dim=obs_dim,
            action_dim=action_dim,
            hidden_dim=config.HIDDEN_DIM,
        ).to(device)

        self.optimizer = optim.Adam(self.policy.parameters(), lr=config.LEARNING_RATE)

        self.buffer = RecurrentRolloutBuffer(
            traj_len=config.TRAJ_LEN,
            num_agents=config.NUM_AGENTS,
            obs_dim=obs_dim,
            device=device,
        )

        self.update_count = 0

    def _build_policy_obs(self, obs):
        if isinstance(obs, list):
            obs = np.array(obs)
        obs = np.asarray(obs, dtype=np.float32)
        if obs.ndim == 1:
            obs = obs[None, :]

        # Already policy-ready (e.g., from stored training chunks).
        if obs.shape[-1] == self.obs_dim:
            return obs

        # Environment raw observation path.
        if obs.shape[-1] == config.BASE_OBS_DIM:
            return self.communication_manager.build_policy_obs(obs)

        raise ValueError(f"Unexpected observation dim: {obs.shape[-1]}, expected {self.obs_dim} or {config.BASE_OBS_DIM}")
    
    
    def select_action(self, obs, hidden_in=None, deterministic=False):
        policy_obs = self._build_policy_obs(obs)
        obs_tensor = torch.FloatTensor(policy_obs).to(self.device)
        hidden_t = None
        if config.USE_GRU:
            if hidden_in is None:
                hidden_t = torch.zeros(1, obs_tensor.shape[0], config.HIDDEN_DIM, device=self.device)
            else:
                hidden_t = torch.FloatTensor(hidden_in).to(self.device).unsqueeze(0)
        with torch.no_grad():
            actions, log_probs, values, hidden_out = self.policy.get_action(
                obs_tensor, hidden_t, deterministic
            )
        actions = actions.cpu().numpy()
        log_probs = None if log_probs is None else log_probs.cpu().numpy()
        values = values.cpu().numpy().squeeze()
        if hidden_out is not None:
            hidden_out = hidden_out.squeeze(0).cpu().numpy()
        return actions, log_probs, values, hidden_out, policy_obs


    def evaluate_value(self, obs, hidden_in=None):
        policy_obs = self._build_policy_obs(obs)
        obs_tensor = torch.FloatTensor(policy_obs).to(self.device)
        hidden_t = None
        if config.USE_GRU and hidden_in is not None:
            hidden_t = torch.FloatTensor(hidden_in).to(self.device).unsqueeze(0)
        with torch.no_grad():
            _, values, _ = self.policy.forward(obs_tensor, hidden_t)
        return values.cpu().numpy().squeeze()


    def store_sequence(self, **kwargs):
        self.buffer.add_sequence(**kwargs)
    
    
    def update(self):
        self.buffer.compute_advantages_and_returns()
        data = self.buffer.get_all_data()
        data["advantages"] = normalize_advantages(data["advantages"])

        total_actor_loss = 0.0
        total_critic_loss = 0.0
        total_entropy = 0.0
        total_batches = 0

        for _ in range(config.EPOCHS_PER_UPDATE):
            mini_batches = create_mini_batches_seq(data, config.BATCH_SIZE)
            for batch in mini_batches:
                obs = batch["observations"]  # (B, T, obs_dim)
                actions = batch["actions"]
                old_log_probs = batch["log_probs"]
                advantages = batch["advantages"]
                returns = batch["returns"]
                masks = batch["masks"]
                hidden_init = batch["hidden_init"] if config.USE_GRU else None
                if hidden_init is not None:
                    hidden_init = hidden_init.unsqueeze(0)

                new_log_probs, values, entropy, _ = self.policy.evaluate_actions(
                    obs, actions, masks, hidden_init
                )

                ratio = torch.exp(new_log_probs - old_log_probs)
                surr1 = ratio * advantages
                surr2 = torch.clamp(ratio, 1.0 - config.CLIP_EPSILON, 1.0 + config.CLIP_EPSILON) * advantages
                actor_loss = -(torch.min(surr1, surr2) * masks).sum() / masks.sum().clamp(min=1.0)

                critic_loss = ((values - returns) ** 2 * masks).sum() / masks.sum().clamp(min=1.0)

                entropy_loss = -(entropy * masks).sum() / masks.sum().clamp(min=1.0)

                loss = actor_loss + 0.5 * critic_loss + 0.01 * entropy_loss

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=0.5)
                self.optimizer.step()

                total_actor_loss += actor_loss.item()
                total_critic_loss += critic_loss.item()
                total_entropy += (-entropy_loss).item()
                total_batches += 1

        self.buffer.clear()
        self.update_count += 1
        stats = {
            "actor_loss": total_actor_loss / total_batches,
            "critic_loss": total_critic_loss / total_batches,
            "entropy": total_entropy / total_batches,
            "update_count": self.update_count,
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


# ==================== 备注 ====================
# 单元测试部分已移除，需结合环境运行集成测试。