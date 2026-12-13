from __future__ import annotations

from strategy.adapters.base import StrategyGameAdapter


def _build() -> dict[str, StrategyGameAdapter]:
    from strategy.adapters.checkers import CheckersStrategyAdapter
    from strategy.adapters.four_in_a_row import FourInARowStrategyAdapter
    from strategy.adapters.kingdomino import KingdominoStrategyAdapter
    from strategy.adapters.odin import OdinStrategyAdapter
    from strategy.adapters.schotten_totten import SchottenTottenStrategyAdapter

    adapters = (
        FourInARowStrategyAdapter(),
        SchottenTottenStrategyAdapter(),
        KingdominoStrategyAdapter(),
        OdinStrategyAdapter(),
        CheckersStrategyAdapter(),
    )
    return {adapter.game_key: adapter for adapter in adapters}


_ADAPTERS: dict[str, StrategyGameAdapter] = {}


def get_strategy_adapter(game_key: str) -> StrategyGameAdapter:
    if not _ADAPTERS:
        _ADAPTERS.update(_build())
    try:
        return _ADAPTERS[game_key]
    except KeyError as exc:
        raise ValueError(f"strategy analysis is not available for {game_key!r}") from exc


def strategy_game_keys() -> tuple[str, ...]:
    if not _ADAPTERS:
        _ADAPTERS.update(_build())
    return tuple(_ADAPTERS)


__all__ = ["get_strategy_adapter", "strategy_game_keys"]
