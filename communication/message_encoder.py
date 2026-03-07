"""Encode local observations into compact communication messages."""

import numpy as np


class MessageEncoder:
    """Stateless encoder with fixed random projection for low overhead."""

    def __init__(self, obs_size, message_dim, num_actions, seed=42):
        self.obs_size = obs_size
        self.message_dim = message_dim
        self.num_actions = num_actions

        # [self_info(4), map_stats(5), intent_one_hot(A), risk(1)]
        self.feature_dim = 10 + self.num_actions
        rng = np.random.default_rng(seed)
        self.proj = rng.normal(0.0, 1.0, size=(self.feature_dim, self.message_dim)).astype(np.float32)
        self.bias = rng.normal(0.0, 0.05, size=(self.message_dim,)).astype(np.float32)

    def _build_features(self, obs, intent_action, risk_score):
        self_info = obs[:4].astype(np.float32)
        local_map = obs[4:4 + self.obs_size]

        occupied_ratio = float(np.mean(local_map >= 0.50))
        obstacle_ratio = float(np.mean(np.isclose(local_map, 0.25, atol=1e-3)))
        agent_ratio = float(np.mean(np.isclose(local_map, 0.50, atol=1e-3)))
        self_ratio = float(np.mean(np.isclose(local_map, 0.75, atol=1e-3)))
        goal_ratio = float(np.mean(np.isclose(local_map, 1.00, atol=1e-3)))

        map_stats = np.array(
            [occupied_ratio, obstacle_ratio, agent_ratio, self_ratio, goal_ratio],
            dtype=np.float32,
        )

        intent_one_hot = np.zeros(self.num_actions, dtype=np.float32)
        intent_one_hot[intent_action] = 1.0

        risk = np.array([risk_score], dtype=np.float32)
        return np.concatenate([self_info, map_stats, intent_one_hot, risk], axis=0)

    def encode(self, obs, intent_action, risk_score):
        features = self._build_features(obs, intent_action, risk_score)
        return np.tanh(features @ self.proj + self.bias).astype(np.float32)
