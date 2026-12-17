"""Shared argparse helpers for the ``cli.*`` tools.

Every CLI declares some combination of ``--game``, ``--seed``, and an
``--agents``/``--players`` list. Historically each tool declared these
flags with slightly different help strings (and, more insidiously,
slightly different defaults: ``--games`` was 50 in one tool and 100 in
another). This module pins the canonical shape in one place so new CLIs
opt into the framework-wide defaults rather than reinventing them.

Callers still own their own ``argparse.ArgumentParser`` — these helpers
just ``add_argument`` the relevant flags and return the parser for
chaining. Keeping helpers additive (never hiding the parser) leaves
CLIs free to add tool-specific flags after calling.

Usage::

    parser = argparse.ArgumentParser(description="Run tournament")
    add_game_arg(parser)
    add_seed_arg(parser)
    add_agent_list_arg(parser, flag="--agents", short="-a")
    parser.add_argument("--games", type=int, default=50)
    args = parser.parse_args()
"""

from __future__ import annotations

import argparse
import warnings
from collections import Counter

from agents.defaults import VALID_AGENT_KEYS
from engine.logging import configure_logging
from games.registry import get_game_keys


def deprecated_checkpoint_dir(value: str) -> str:
    """Keep old command lines parseable without implying a checkpoint was scored."""
    warnings.warn(
        "--rl-checkpoint-dir is deprecated and ignored. Use gt-score-rl-checkpoint for RL.",
        FutureWarning,
        stacklevel=2,
    )
    return value


def add_game_arg(
    parser: argparse.ArgumentParser,
    *,
    required: bool = True,
    help_text: str | None = None,
) -> argparse.ArgumentParser:
    """Add the standard ``--game/-g`` flag with the current game registry.

    The ``choices`` list is sourced from :mod:`games.registry`, so adding
    a new game makes every CLI accept it automatically without per-tool
    edits.
    """
    parser.add_argument(
        "--game",
        "-g",
        choices=list(get_game_keys()),
        required=required,
        help=help_text or "Game to play (see games/registry.py for the full list).",
    )
    return parser


def agent_labels_for_slots(agent_names: list[str]) -> list[str]:
    """Keep repeated agent types as distinct benchmark/tournament seats."""
    from agents.defaults import TOURNAMENT, create_agent

    counts = Counter(name.lower() for name in agent_names)
    seen: Counter[str] = Counter()
    labels = []
    for name in agent_names:
        key = name.lower()
        base = "Human" if key == "human" else create_agent(name, profile=TOURNAMENT).label
        seen[key] += 1
        labels.append(f"{base} #{seen[key]}" if counts[key] > 1 else base)
    return labels


def add_seed_arg(
    parser: argparse.ArgumentParser,
    *,
    default: int | None = None,
    help_text: str | None = None,
) -> argparse.ArgumentParser:
    """Add the standard ``--seed`` flag.

    Seeds thread through the game constructor *and* every per-CLI RNG;
    a single integer deterministically reproduces the entire run.
    """
    parser.add_argument(
        "--seed",
        type=int,
        default=default,
        help=help_text or "Master RNG seed. None = non-deterministic.",
    )
    return parser


def add_agent_list_arg(
    parser: argparse.ArgumentParser,
    *,
    flag: str = "--agents",
    short: str | None = "-a",
    required: bool = True,
    include_human: bool = False,
    help_text: str | None = None,
) -> argparse.ArgumentParser:
    """Add an ``--agents`` (or ``--players``) positional-like list flag.

    Accepts one or more of :data:`agents.defaults.VALID_AGENT_KEYS`
    (plus ``human`` when ``include_human=True``). Duplicates are allowed
    — CLIs that care about uniqueness (e.g. the tournament slot
    labeller) deduplicate themselves.

    ``flag`` is parametrised so ``cli/play_game`` can keep its historic
    ``--players`` name while ``cli/run_tournament`` uses ``--agents``
    without maintaining two nearly identical helpers.
    """
    names = [flag]
    if short:
        names.append(short)

    valid = list(VALID_AGENT_KEYS)
    if include_human:
        valid = ["human", *valid]

    parser.add_argument(
        *names,
        nargs="+",
        type=str.lower,
        choices=valid,
        required=required,
        help=(
            help_text
            or (
                "Agent types, one per seat. Valid choices: "
                + ", ".join(valid)
                + ". Repeat a type for self-play."
            )
        ),
    )
    return parser


def add_parallel_args(
    parser: argparse.ArgumentParser,
    *,
    workers_default: int | None = None,
) -> argparse.ArgumentParser:
    """Add the ``--parallel/-p`` and ``--workers/-w`` flags.

    ``workers_default=None`` means "auto" (``ParallelGameRunner`` uses
    ``cpu_count - 1``).
    """
    parser.add_argument(
        "--parallel",
        "-p",
        action="store_true",
        help="Run games in parallel using multiprocessing.",
    )
    parser.add_argument(
        "--workers",
        "-w",
        type=int,
        default=workers_default,
        help=("Number of worker processes (parallel mode). None = auto (max(1, cpu_count - 1))."),
    )
    return parser


def add_logging_args(
    parser: argparse.ArgumentParser,
) -> argparse.ArgumentParser:
    """Add ``--verbose`` / ``--quiet`` controls for the framework logger.

    These are mutually exclusive — verbose wins if both are passed.
    The flags map to :func:`engine.logging.configure_logging`; CLIs
    should call :func:`configure_from_args` in ``main()`` once the
    args are parsed.
    """
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--verbose",
        "-V",
        action="store_true",
        help="Emit DEBUG-level framework logs.",
    )
    group.add_argument(
        "--quiet",
        "-Q",
        action="store_true",
        help="Suppress INFO-level framework logs (only WARNING and above).",
    )
    return parser


def configure_from_args(args: argparse.Namespace) -> None:
    """Apply ``--verbose``/``--quiet`` from a parsed namespace.

    Safe to call even if the CLI didn't add the logging args — the
    defaults (``verbose=False``, ``quiet=False``) produce the standard
    INFO-level configuration.
    """
    configure_logging(
        verbose=getattr(args, "verbose", False),
        quiet=getattr(args, "quiet", False),
    )
