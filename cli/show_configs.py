"""
CLI tool: Display stored agent configurations.

Usage:
    python -m cli.show_configs
    python -m cli.show_configs --game odin --agent heuristic
    python -m cli.show_configs --game odin --agent heuristic --version 1
"""

from __future__ import annotations

import argparse
import json

from engine.config_registry import ConfigRegistry


def main() -> None:
    parser = argparse.ArgumentParser(description="Display agent configs")
    parser.add_argument("--game", "-g", default=None)
    parser.add_argument("--agent", "-a", default=None)
    parser.add_argument("--version", "-v", type=int, default=None)
    parser.add_argument("--config-dir", default="configs")
    args = parser.parse_args()

    registry = ConfigRegistry(base_dir=args.config_dir)

    if args.game and args.agent:
        if args.version:
            entry = registry.load(args.game, args.agent, args.version)
            print(f"{entry}")
            print(json.dumps(entry.to_dict(), indent=2))
        else:
            versions = registry.list_versions(args.game, args.agent)
            if not versions:
                print(f"No configs for {args.game}/{args.agent}")
            else:
                print(f"Configs for {args.game}/{args.agent}:")
                for v in versions:
                    fitness = v.metadata.get("fitness", "N/A")
                    print(f"  v{v.version:03d} | {v.created_at[:19]} | fitness={fitness}")
    else:
        print(registry.summary())


if __name__ == "__main__":
    main()
