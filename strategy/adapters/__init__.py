"""Game-specific feature and action-family adapters."""

from strategy.adapters.base import StrategyGameAdapter
from strategy.adapters.registry import get_strategy_adapter

__all__ = ["StrategyGameAdapter", "get_strategy_adapter"]
