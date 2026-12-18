"""Implementação tabular do agente Q-Learning (NumPy) e agente aleatório."""

from __future__ import annotations

from pathlib import Path
import random

import numpy as np

from environment.config import NUM_ACTIONS, NUM_STATES


class QLearningAgent:
    """
    Agente autônomo baseado em Q-Learning tabular (432 estados × 5 ações).

    Atualização:
        Q(s,a) <- Q(s,a) + alpha * [r + gamma * max_a' Q(s',a') - Q(s,a)]
    """

    is_random_agent: bool = False

    def __init__(
        self,
        name: str = "Q-Agent",
        num_states: int = NUM_STATES,
        num_actions: int = NUM_ACTIONS,
        alpha: float = 0.1,
        gamma: float = 0.95,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.995,
        seed: int | None = None,
    ) -> None:
        self.name = name
        self.num_states = num_states
        self.num_actions = num_actions
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.epsilon = float(epsilon)
        self.epsilon_min = float(epsilon_min)
        self.epsilon_decay = float(epsilon_decay)
        self.seed = seed

        self.rng = random.Random(seed)
        self.q_table = np.zeros((num_states, num_actions), dtype=np.float64)

        # Telemetria didática para exibição na interface
        self.last_state: int = 0
        self.last_action: int = 0
        self.last_was_exploration: bool = False
        self.total_updates: int = 0
        self.exploration_decisions: int = 0
        self.exploitation_decisions: int = 0

    @property
    def last_q_values(self) -> np.ndarray:
        """Retorna uma cópia da linha Q(s, ·) do último estado observado."""
        return self.q_table[self.last_state].copy()

    @property
    def learned_states_count(self) -> int:
        """Quantidade de estados com pelo menos um valor Q diferente de zero."""
        return int(np.count_nonzero(np.any(self.q_table != 0.0, axis=1)))

    def select_action(
        self,
        state: int,
        training: bool = True,
        epsilon_override: float | None = None,
    ) -> int:
        """
        Seleciona uma ação utilizando política epsilon-greedy.

        Quando `training=False` (avaliação/demonstração), utiliza epsilon = 0.0
        a menos que `epsilon_override` seja informado.
        """
        if not (0 <= state < self.num_states):
            raise ValueError(f"Estado inválido: {state}")

        eps = (
            (self.epsilon if training else 0.0)
            if epsilon_override is None
            else float(epsilon_override)
        )
        self.last_state = state

        if eps > 0.0 and self.rng.random() < eps:
            action = self.rng.randrange(self.num_actions)
            self.last_was_exploration = True
            self.exploration_decisions += 1
            self.last_action = action
            return action

        # Exploitation: escolhe argmax Q(s, a) com desempate uniforme
        q_vals: list[float] = self.q_table[state].tolist()
        max_q = max(q_vals)

        best_actions = [
            idx for idx, val in enumerate(q_vals) if abs(val - max_q) <= 1e-12
        ]
        if len(best_actions) == 1:
            action = best_actions[0]
        else:
            action = best_actions[self.rng.randrange(len(best_actions))]

        self.last_was_exploration = False
        self.exploitation_decisions += 1
        self.last_action = action
        return action

    def update(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        done: bool = False,
    ) -> float:
        """
        Atualiza Q(s,a) segundo a equação de Bellman do Q-Learning.

        Retorna o erro TD calculado.
        """
        current_q = float(self.q_table[state, action])
        max_next_q = 0.0 if done else max(self.q_table[next_state].tolist())
        td_target = float(reward) + self.gamma * max_next_q
        td_error = td_target - current_q
        self.q_table[state, action] = current_q + self.alpha * td_error
        self.total_updates += 1
        return td_error

    def decay_epsilon(self) -> float:
        """Reduz epsilon gradualmente respeitando epsilon_min."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        return self.epsilon

    def save(self, filepath: str | Path) -> Path:
        """Salva a tabela Q em arquivo binário NumPy (.npy)."""
        path = Path(filepath)
        if path.suffix != ".npy":
            path = path.with_suffix(".npy")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, self.q_table)
        return path

    def load(self, filepath: str | Path) -> None:
        """Carrega a tabela Q de um arquivo .npy e valida suas dimensões."""
        path = Path(filepath)
        loaded = np.load(path)
        expected_shape = (self.num_states, self.num_actions)
        if loaded.shape != expected_shape:
            raise ValueError(
                f"Dimensão inválida da tabela Q em {path}: {loaded.shape}, esperado {expected_shape}."
            )
        self.q_table = loaded.astype(np.float64, copy=True)


class RandomAgent:
    """Agente puramente aleatório para o Modo de Comparação e baseline experimental."""

    is_random_agent: bool = True

    def __init__(
        self,
        name: str = "Agente Aleatório",
        num_actions: int = NUM_ACTIONS,
        seed: int | None = None,
    ) -> None:
        self.name = name
        self.num_actions = num_actions
        self.epsilon = 1.0
        self.rng = random.Random(seed)
        self.q_table = None
        self.last_state: int = 0
        self.last_action: int = 0
        self.last_was_exploration: bool = True

    @property
    def last_q_values(self) -> np.ndarray:
        return np.zeros(self.num_actions, dtype=np.float64)

    def select_action(
        self,
        state: int,
        training: bool = False,
        epsilon_override: float | None = None,
    ) -> int:
        self.last_state = state
        self.last_was_exploration = True
        action = self.rng.randrange(self.num_actions)
        self.last_action = action
        return action
