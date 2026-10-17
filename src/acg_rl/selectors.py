"""Uniform, scalar proxy, independent, and joint exploratory bandit prototypes."""

import math
import random
from dataclasses import asdict

from acg_rl.tasks import TaskConfig


class Selector:
    """EWMA value estimates over legal configurations or independent dimensions.

    Only call update after an isolated training block for the selected config,
    using evaluation.learning_value(...)["gain"]. Uniform and scalar stay fixed.
    These small baselines are deliberately easy to inspect and replace.
    """

    def __init__(
        self,
        configs: list[TaskConfig],
        strategy: str,
        seed: int = 42,
        exploration: float = 0.1,
        temperature: float = 0.1,
        alpha: float = 0.2,
    ):
        if not configs or len({c.key for c in configs}) != len(configs):
            raise ValueError("Supply nonempty, unique legal training configurations")
        if strategy not in {"uniform", "scalar", "independent", "joint"}:
            raise ValueError("Unknown selector strategy")
        if not 0 < exploration <= 1 or temperature <= 0 or not 0 < alpha <= 1:
            raise ValueError("Invalid exploration, temperature, or alpha")
        self.configs = configs
        self.strategy = strategy
        self.rng = random.Random(seed)
        self.exploration, self.temperature, self.alpha = exploration, temperature, alpha
        self.values: dict[str, float] = {}

    def _features(self, config: TaskConfig) -> list[str]:
        return [f"{name}={value}" for name, value in asdict(config).items()]

    def probabilities(self) -> list[float]:
        if self.strategy == "uniform":
            return [1 / len(self.configs)] * len(self.configs)
        if self.strategy == "scalar":
            # A fixed scalar proxy: log size of the secret-code search space.
            scores = [
                math.log(c.symbols**c.length if c.repeats else math.perm(c.symbols, c.length))
                for c in self.configs
            ]
            weights = scores
        else:
            scores = [
                self.values.get(c.key, 0.0)
                if self.strategy == "joint"
                else sum(self.values.get(f, 0.0) for f in self._features(c))
                / len(self._features(c))
                for c in self.configs
            ]
            peak = max(scores)
            weights = [math.exp((score - peak) / self.temperature) for score in scores]
        total = sum(weights)
        return [
            (1 - self.exploration) * w / total + self.exploration / len(weights) for w in weights
        ]

    def sample(self) -> TaskConfig:
        return self.rng.choices(self.configs, weights=self.probabilities(), k=1)[0]

    def update(self, config: TaskConfig, gain: float):
        if config not in self.configs or not math.isfinite(gain) or not -1 <= gain <= 1:
            raise ValueError("Expected a legal training configuration and accuracy gain in [-1, 1]")
        if self.strategy in {"uniform", "scalar"}:
            return
        keys = [config.key] if self.strategy == "joint" else self._features(config)
        for key in keys:
            old = self.values.get(key, 0.0)
            self.values[key] = old + self.alpha * (gain - old)

    def state_dict(self) -> dict:
        return {
            "strategy": self.strategy,
            "config_keys": [c.key for c in self.configs],
            "exploration": self.exploration,
            "temperature": self.temperature,
            "alpha": self.alpha,
            "values": dict(self.values),
            "rng_state": self.rng.getstate(),
        }
