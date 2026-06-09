"""
Policy/value network scaffold for RL agents.

This module provides the interface and a simple MLP implementation.
For production use, replace with game-specific architectures.

Requires PyTorch (optional dependency).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, List, Optional, Tuple


class PolicyValueNetwork(ABC):
    """Abstract interface for policy-value networks."""

    @abstractmethod
    def predict(self, state_encoding: Any) -> Tuple[List[float], float]:
        """Predict action probabilities and state value.

        Args:
            state_encoding: Encoded state (tensor or array).

        Returns:
            (action_probs, value) where action_probs is a distribution
            over the action space and value is in [-1, 1].
        """
        ...

    @abstractmethod
    def train_batch(
        self,
        states: List[Any],
        target_policies: List[List[float]],
        target_values: List[float],
    ) -> float:
        """Train on a batch of examples. Returns loss."""
        ...

    @abstractmethod
    def save(self, path: str) -> None:
        ...

    @abstractmethod
    def load(self, path: str) -> None:
        ...


def create_mlp_network(
    input_size: int,
    action_size: int,
    hidden_sizes: Tuple[int, ...] = (256, 128),
) -> Optional[Any]:
    """Create a simple MLP policy-value network.

    Returns None if PyTorch is not available.
    """
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
    except ImportError:
        return None

    class MLPPolicyValue(nn.Module, PolicyValueNetwork):
        def __init__(self) -> None:
            nn.Module.__init__(self)
            layers = []
            prev = input_size
            for h in hidden_sizes:
                layers.extend([nn.Linear(prev, h), nn.ReLU()])
                prev = h
            self.shared = nn.Sequential(*layers)
            self.policy_head = nn.Linear(prev, action_size)
            self.value_head = nn.Linear(prev, 1)
            self.optimizer = torch.optim.Adam(self.parameters(), lr=1e-3)

        def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            shared = self.shared(x)
            policy = F.softmax(self.policy_head(shared), dim=-1)
            value = torch.tanh(self.value_head(shared))
            return policy, value

        def predict(self, state_encoding: Any) -> Tuple[List[float], float]:
            self.eval()
            with torch.no_grad():
                x = torch.FloatTensor(state_encoding).unsqueeze(0)
                policy, value = self.forward(x)
                return policy.squeeze().tolist(), value.item()

        def train_batch(
            self,
            states: List[Any],
            target_policies: List[List[float]],
            target_values: List[float],
        ) -> float:
            self.train()
            x = torch.FloatTensor(states)
            tp = torch.FloatTensor(target_policies)
            tv = torch.FloatTensor(target_values).unsqueeze(-1)

            policy, value = self.forward(x)
            policy_loss = -torch.sum(tp * torch.log(policy + 1e-8)) / x.size(0)
            value_loss = F.mse_loss(value, tv)
            loss = policy_loss + value_loss

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            return loss.item()

        def save(self, path: str) -> None:
            torch.save(self.state_dict(), path)

        def load(self, path: str) -> None:
            self.load_state_dict(torch.load(path))

    return MLPPolicyValue()
