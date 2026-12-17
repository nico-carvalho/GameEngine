"""Compatibility imports for older workers and serialized tournament factories."""

from experiments.parallel import (
    AgentFactory as AgentFactory,
)
from experiments.parallel import (
    GameFactory as GameFactory,
)
from experiments.parallel import (
    GameTask as GameTask,
)
from experiments.parallel import (
    ParallelGameRunner as ParallelGameRunner,
)
from experiments.parallel import (
    _run_single_game as _run_single_game,
)
from experiments.parallel import (
    match_agents as match_agents,
)
