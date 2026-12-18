"""Configurações centralizadas do ambiente de combate, hitboxes e Q-Learning."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"


class Action(IntEnum):
    """Cinco ações disponíveis para cada agente."""

    NEUTRAL = 0
    ATTACK = 1
    PARRY = 2
    DASH = 3
    PROJECTILE = 4


ACTION_NAMES: dict[Action, str] = {
    Action.NEUTRAL: "Neutro",
    Action.ATTACK: "Ataque",
    Action.PARRY: "Parry",
    Action.DASH: "Dash",
    Action.PROJECTILE: "Projétil",
}

ACTION_SHORT_NAMES: dict[Action, str] = {
    Action.NEUTRAL: "NEU",
    Action.ATTACK: "ATK",
    Action.PARRY: "PAR",
    Action.DASH: "DSH",
    Action.PROJECTILE: "PRJ",
}

ACTIVE_ACTIONS: tuple[Action, ...] = (
    Action.ATTACK,
    Action.PARRY,
    Action.DASH,
    Action.PROJECTILE,
)

COOLDOWN_ACTIONS: tuple[Action, ...] = (
    Action.PARRY,
    Action.DASH,
    Action.PROJECTILE,
)

NUM_ACTIONS: int = len(Action)

# Espaço de estados discreto:
# 3 (distância) × 3 (HP próprio) × 3 (HP adv) × 2 (stun próprio) × 2 (stun adv)
# × 8 (recargas próprias: PAR, DSH, PRJ) × 2 (recarga Parry adv)
# × 3 (projétil vindo em direção ao agente: Nenhum, Longe, Perto/Iminente)
# = 5.184 estados discretos
NUM_STATES: int = 3 * 3 * 3 * 2 * 2 * (2**3) * 2 * 3


@dataclass
class CombatConfig:
    """Parâmetros das mecânicas de combate, geometria de hitboxes, timer e recompensas."""

    initial_hp: int = 100
    attack_damage: int = 10
    projectile_damage: int = 8
    reflected_projectile_damage: int = 8
    stun_duration: int = 2

    # Cooldown por habilidade (Neutro e Ataque básico não possuem recarga)
    neutral_cooldown: int = 0
    attack_cooldown: int = 0
    parry_cooldown: int = 2
    dash_cooldown: int = 1
    projectile_cooldown: int = 2

    # Arena e movimentação (em unidades da arena)
    initial_distance: int = 8
    melee_range: int = 1
    min_distance: int = 1
    max_arena_distance: int = 10
    dash_distance: int = 2

    # Geometria física de Hitboxes e Projéteis viajantes (sem limite de alcance)
    hurtbox_half_width: float = 0.35
    attack_hitbox_reach: float = 0.75
    parry_hitbox_reach: float = 0.40
    projectile_half_width: float = 0.25
    projectile_speed: float = 2.5

    # Timer da partida (em turnos) e detecção de stalling
    max_turns: int = 60
    stall_turn_threshold: int = 4
    stall_penalty: float = 2.0
    timeout_stalling_penalty: float = 6.0

    # Recompensas terminais e penalidades
    win_reward: float = 20.0
    loss_reward: float = -20.0
    draw_reward: float = -10.0  # Em caso de empate, ambos perdem 10
    invalid_action_penalty: float = 1.0

    # Critério de desempate ao fim do timer: maior vida vence
    timeout_win_by_hp: bool = True

    def get_action_cooldown(self, action: Action | int) -> int:
        """Retorna o tempo de recarga (em turnos) da ação informada."""
        act = Action(int(action))
        if act == Action.ATTACK:
            return self.attack_cooldown
        if act == Action.PARRY:
            return self.parry_cooldown
        if act == Action.DASH:
            return self.dash_cooldown
        if act == Action.PROJECTILE:
            return self.projectile_cooldown
        return self.neutral_cooldown

    def initial_positions(self) -> tuple[float, float]:
        """Calcula posições iniciais simétricas na arena 2D lateral."""
        if self.initial_distance > self.max_arena_distance:
            raise ValueError("initial_distance não pode exceder max_arena_distance.")
        if self.initial_distance < self.min_distance:
            raise ValueError("initial_distance não pode ser menor que min_distance.")
        margin = (self.max_arena_distance - self.initial_distance) / 2.0
        pos_a = float(margin)
        pos_b = float(margin + self.initial_distance)
        return pos_a, pos_b


@dataclass
class QLearningConfig:
    """Hiperparâmetros do algoritmo Q-Learning tabular e treinamento."""

    alpha: float = 0.1
    gamma: float = 0.95
    epsilon_start: float = 1.0
    epsilon_min: float = 0.05
    epsilon_decay: float = 0.9985
    episodes: int = 30_000
    eval_interval: int = 1_000
    eval_episodes: int = 300
    selfplay_eval_random_opening_turns: int = 2
    seed: int = 42
