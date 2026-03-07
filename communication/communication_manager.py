"""Event-triggered local communication manager for MAPF agents."""

import numpy as np

from config import config
from .message_encoder import MessageEncoder
from .message_aggregator import MessageAggregator


class CommunicationManager:
    """Build communication vectors and append them to policy observations."""

    def __init__(self):
        self.enabled = bool(config.USE_COMMUNICATION)
        self.message_dim = int(config.MESSAGE_DIM)
        self.radius = max(1, int(config.COMMUNICATION_RADIUS))
        self.max_neighbors = max(1, int(config.COMMUNICATION_MAX_NEIGHBORS))
        self.trigger_mode = str(config.COMMUNICATION_TRIGGER).lower()
        self.comm_type = str(config.COMMUNICATION_TYPE).lower()
        self.congestion_threshold = max(1, int(config.COMMUNICATION_CONGESTION_THRESHOLD))
        self.similarity_threshold = float(config.COMMUNICATION_SIMILARITY_THRESHOLD)

        self.obs_size = int(config.OBS_SIZE)
        self.num_actions = int(config.NUM_ACTIONS)
        self.map_size = int(config.MAP_SIZE)

        self.encoder = MessageEncoder(
            obs_size=self.obs_size,
            message_dim=self.message_dim,
            num_actions=self.num_actions,
            seed=int(config.COMMUNICATION_SEED),
        )
        self.aggregator = MessageAggregator(
            radius=self.radius,
            use_attention=bool(config.COMMUNICATION_USE_ATTENTION),
        )

    def build_policy_obs(self, raw_obs):
        obs = np.asarray(raw_obs, dtype=np.float32)
        if obs.ndim == 1:
            obs = obs[None, :]

        if not self.enabled or self.comm_type != "event":
            return obs

        num_agents = obs.shape[0]
        if num_agents <= 1:
            zeros = np.zeros((num_agents, self.message_dim), dtype=np.float32)
            return np.concatenate([obs, zeros], axis=1)

        positions = self._decode_positions(obs)
        intents = np.array([self._infer_intent_action(obs[i]) for i in range(num_agents)], dtype=np.int64)
        targets = np.array([positions[i] + self._action_to_delta(intents[i]) for i in range(num_agents)], dtype=np.int32)

        neighbor_ids, neighbor_dists = self._collect_neighbors(positions)
        trigger_flags, risk_scores = self._compute_triggers(
            obs=obs,
            positions=positions,
            intents=intents,
            targets=targets,
            neighbor_ids=neighbor_ids,
        )

        sender_ids = np.where(trigger_flags)[0]
        sender_messages = {}
        for agent_id in sender_ids:
            sender_messages[agent_id] = self.encoder.encode(
                obs=obs[agent_id],
                intent_action=int(intents[agent_id]),
                risk_score=float(risk_scores[agent_id]),
            )

        comm_vectors = np.zeros((num_agents, self.message_dim), dtype=np.float32)
        for i in range(num_agents):
            if not trigger_flags[i]:
                continue
            incoming = []
            distances = []
            sender_risks = []

            for idx, n_id in enumerate(neighbor_ids[i]):
                if n_id == i or n_id not in sender_messages:
                    continue
                incoming.append(sender_messages[n_id])
                distances.append(neighbor_dists[i][idx])
                sender_risks.append(risk_scores[n_id])

            aggregated = self.aggregator.aggregate(incoming, distances, sender_risks)
            if aggregated is not None:
                comm_vectors[i] = aggregated

        return np.concatenate([obs, comm_vectors], axis=1)

    def _decode_positions(self, obs):
        coords = np.clip(obs[:, :2], 0.0, 1.0) * float(self.map_size)
        coords = np.rint(coords).astype(np.int32)
        coords = np.clip(coords, 0, self.map_size - 1)
        return coords

    def _infer_intent_action(self, obs_i):
        rel_x = float(obs_i[2])
        rel_y = float(obs_i[3])
        eps = 1e-4
        if abs(rel_x) < eps and abs(rel_y) < eps:
            return 0
        if abs(rel_x) >= abs(rel_y):
            return 4 if rel_x > 0 else 3
        return 2 if rel_y > 0 else 1

    def _action_to_delta(self, action):
        dx, dy = config.ACTION_TO_DELTA[int(action)]
        return np.array([dx, dy], dtype=np.int32)

    def _collect_neighbors(self, positions):
        n = len(positions)
        neighbor_ids = [[] for _ in range(n)]
        neighbor_dists = [[] for _ in range(n)]
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                dist = abs(int(positions[i][0]) - int(positions[j][0])) + abs(int(positions[i][1]) - int(positions[j][1]))
                if dist <= self.radius:
                    neighbor_ids[i].append(j)
                    neighbor_dists[i].append(float(dist))

            if len(neighbor_ids[i]) > self.max_neighbors:
                order = np.argsort(np.asarray(neighbor_dists[i], dtype=np.float32))[: self.max_neighbors]
                neighbor_ids[i] = [neighbor_ids[i][k] for k in order]
                neighbor_dists[i] = [neighbor_dists[i][k] for k in order]

        return neighbor_ids, neighbor_dists

    def _compute_triggers(self, obs, positions, intents, targets, neighbor_ids):
        num_agents = len(obs)
        conflict_flags = np.zeros(num_agents, dtype=bool)
        congestion_flags = np.zeros(num_agents, dtype=bool)
        similarity_flags = np.zeros(num_agents, dtype=bool)
        risk_scores = np.zeros(num_agents, dtype=np.float32)

        local_maps = obs[:, 4:4 + self.obs_size]

        for i in range(num_agents):
            neighbors = neighbor_ids[i]
            if not neighbors:
                continue

            congestion_flags[i] = len(neighbors) >= self.congestion_threshold
            conflict_count = 0

            for j in neighbors:
                same_target = np.array_equal(targets[i], targets[j])
                swap_conflict = np.array_equal(targets[i], positions[j]) and np.array_equal(targets[j], positions[i])
                if same_target or swap_conflict:
                    conflict_flags[i] = True
                    conflict_count += 1

                denom = (np.linalg.norm(local_maps[i]) * np.linalg.norm(local_maps[j])) + 1e-6
                cosine_sim = float(np.dot(local_maps[i], local_maps[j]) / denom)
                if cosine_sim >= self.similarity_threshold:
                    similarity_flags[i] = True

            risk_scores[i] = min(1.0, conflict_count / float(max(1, len(neighbors))))

        if self.trigger_mode == "conflict":
            trigger_flags = conflict_flags
        elif self.trigger_mode == "congestion":
            trigger_flags = congestion_flags
        elif self.trigger_mode == "similarity":
            trigger_flags = similarity_flags
        else:
            trigger_flags = conflict_flags | congestion_flags | similarity_flags

        return trigger_flags, risk_scores
