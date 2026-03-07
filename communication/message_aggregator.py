"""Aggregate messages from local neighbors."""

import numpy as np


class MessageAggregator:
    """Distance-aware weighted aggregation with optional attention-like weights."""

    def __init__(self, radius, use_attention=True):
        self.radius = max(1, int(radius))
        self.use_attention = bool(use_attention)

    def aggregate(self, incoming_messages, distances, sender_risks):
        if not incoming_messages:
            return None

        messages = np.asarray(incoming_messages, dtype=np.float32)
        distances = np.asarray(distances, dtype=np.float32)
        sender_risks = np.asarray(sender_risks, dtype=np.float32)

        if self.use_attention:
            # Closer and higher-risk neighbors contribute more.
            weights = np.exp(-distances / float(self.radius)) * (1.0 + sender_risks)
        else:
            weights = np.ones_like(distances, dtype=np.float32)

        weight_sum = float(np.sum(weights))
        if weight_sum <= 1e-6:
            return np.mean(messages, axis=0)
        weights = (weights / weight_sum).reshape(-1, 1)
        return np.sum(messages * weights, axis=0)
