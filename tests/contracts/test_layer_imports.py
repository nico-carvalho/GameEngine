"""Keep new imports pointing towards the engine. Ratchet down existing exceptions."""

import ast

from tests.support.paths import ROOT

# Per layer, list dependencies that require an explicit architectural decision.
FORBIDDEN = {
    "engine": {
        "games",
        "agents",
        "algorithms",
        "experiments",
        "strategy",
        "rl",
        "llm",
        "cli",
        "interface",
        "visualization",
    },
    "algorithms": {
        "games",
        "agents",
        "experiments",
        "strategy",
        "rl",
        "llm",
        "cli",
        "interface",
        "visualization",
    },
    "games": {
        "agents",
        "experiments",
        "strategy",
        "rl",
        "llm",
        "cli",
        "interface",
        "visualization",
        "torch",
    },
    "agents": {"cli", "interface", "strategy", "experiments", "visualization"},
    "experiments": {"cli", "interface", "strategy", "visualization"},
    "strategy": {"cli", "interface", "visualization"},
    "rl": {"cli", "interface", "strategy", "visualization"},
}


def edges():
    for layer, forbidden in FORBIDDEN.items():
        for path in (ROOT / layer).rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8-sig"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [entry.name for entry in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    names = [node.module]
                elif (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, (ast.Name, ast.Attribute))
                    and ast.unparse(node.func)
                    in {"__import__", "importlib.import_module", "import_module"}
                    and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                ):
                    names = [node.args[0].value]
                else:
                    continue
                for name in names:
                    if name.split(".")[0] in forbidden:
                        yield (path.relative_to(ROOT).as_posix(), name)


# Exact historical exceptions, including lazy imports used by spawned workers.
EXISTING = {
    ("engine/environment.py", "agents.base"),
    ("engine/game/base.py", "algorithms.constants"),
    ("engine/parallel.py", "experiments.parallel"),
    ("experiments/search_benchmark_runner.py", "strategy.statistics"),
}


def test_layer_dependencies_do_not_grow():
    observed = set(edges())
    assert not observed - EXISTING, "New cross-layer imports"
    assert not EXISTING - observed, "Remove obsolete exceptions"
