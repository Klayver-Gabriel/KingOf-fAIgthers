"""Controle de episódios, projéteis em voo na arena, timer anti-stalling e recompensas."""

from __future__ import annotations

from typing import Any

from environment.config import Action, CombatConfig
from environment.mechanics import (
    FighterState,
    Projectile,
    TurnResolution,
    compute_distance,
    resolve_simultaneous_turn,
)
from environment.state import observe_for_agent


class FightingEnv:
    """
    Ambiente 2D multiagente com Hitboxes AABB, projéteis físicos viajantes e timer anti-stalling.
    """

    def __init__(
        self,
        config: CombatConfig | None = None,
        name_a: str = "Agente A",
        name_b: str = "Agente B",
    ) -> None:
        self.config = config or CombatConfig()
        self.name_a = name_a
        self.name_b = name_b

        self.fighter_a: FighterState
        self.fighter_b: FighterState
        self.projectiles: list[Projectile] = []
        self._next_proj_id: int = 1
        self.turn: int = 0
        self.time_remaining: int = self.config.max_turns
        self.stall_turns: int = 0
        self.done: bool = False
        self.winner: str | None = None
        self.termination_reason: str | None = None
        self.last_resolution: TurnResolution | None = None
        self.last_reward_a: float = 0.0
        self.last_reward_b: float = 0.0
        self.last_penalties_a: list[str] = []
        self.last_penalties_b: list[str] = []

        self.reset()

    def reset(self) -> tuple[int, int]:
        """Reinicia lutadores, limpa projéteis ativos na arena e reseta o timer."""
        pos_a, pos_b = self.config.initial_positions()
        self.fighter_a = FighterState(
            name=self.name_a,
            hp=self.config.initial_hp,
            position=pos_a,
        )
        self.fighter_b = FighterState(
            name=self.name_b,
            hp=self.config.initial_hp,
            position=pos_b,
        )
        self.projectiles = []
        self._next_proj_id = 1
        self.turn = 0
        self.time_remaining = self.config.max_turns
        self.stall_turns = 0
        self.done = False
        self.winner = None
        self.termination_reason = None
        self.last_resolution = None
        self.last_reward_a = 0.0
        self.last_reward_b = 0.0
        self.last_penalties_a = []
        self.last_penalties_b = []

        return self.get_observations()

    def get_observations(self) -> tuple[int, int]:
        """Retorna as observações discretas (incluindo visão de projéteis) para A e B."""
        state_a = observe_for_agent(
            self.fighter_a, self.fighter_b, self.config, self.projectiles, own_id="A"
        )
        state_b = observe_for_agent(
            self.fighter_b, self.fighter_a, self.config, self.projectiles, own_id="B"
        )
        return state_a, state_b

    @property
    def distance(self) -> int:
        return compute_distance(self.fighter_a, self.fighter_b)

    def _check_termination(self) -> tuple[bool, str | None, str | None]:
        ko_a = self.fighter_a.hp <= 0
        ko_b = self.fighter_b.hp <= 0

        if ko_a and ko_b:
            return True, "DRAW", "DOUBLE_KO"
        if ko_b:
            return True, "A", "KO"
        if ko_a:
            return True, "B", "KO"

        if self.time_remaining <= 0:
            if self.config.timeout_win_by_hp:
                if self.fighter_a.hp > self.fighter_b.hp:
                    return True, "A", "TIME_OVER"
                if self.fighter_b.hp > self.fighter_a.hp:
                    return True, "B", "TIME_OVER"
            return True, "DRAW", "TIME_OVER_DRAW"

        return False, None, None

    def _compute_rewards(
        self,
        resolution: TurnResolution,
        done: bool,
        winner: str | None,
        reason: str | None,
        is_stalling: bool,
    ) -> tuple[float, float]:
        terminal_a = 0.0
        terminal_b = 0.0

        if done:
            if winner == "DRAW":
                terminal_a = self.config.draw_reward
                terminal_b = self.config.draw_reward
            elif winner == "A":
                timeout_pen = (
                    self.config.timeout_stalling_penalty if reason == "TIME_OVER" else 0.0
                )
                terminal_a = self.config.win_reward - timeout_pen
                terminal_b = self.config.loss_reward - timeout_pen
            elif winner == "B":
                timeout_pen = (
                    self.config.timeout_stalling_penalty if reason == "TIME_OVER" else 0.0
                )
                terminal_a = self.config.loss_reward - timeout_pen
                terminal_b = self.config.win_reward - timeout_pen

        cd_penalty_a = (
            self.config.invalid_action_penalty if resolution.invalid_cooldown_a else 0.0
        )
        cd_penalty_b = (
            self.config.invalid_action_penalty if resolution.invalid_cooldown_b else 0.0
        )
        stall_pen = self.config.stall_penalty if (is_stalling and not done) else 0.0

        reward_a = (
            float(resolution.damage_to_b - resolution.damage_to_a)
            + terminal_a
            - cd_penalty_a
            - stall_pen
        )
        reward_b = (
            float(resolution.damage_to_a - resolution.damage_to_b)
            + terminal_b
            - cd_penalty_b
            - stall_pen
        )
        return reward_a, reward_b

    def _collect_turn_penalties(
        self,
        resolution: TurnResolution,
        done: bool,
        winner: str | None,
        reason: str | None,
        is_stalling: bool,
    ) -> tuple[list[str], list[str]]:
        pen_a: list[str] = []
        pen_b: list[str] = []

        if resolution.was_stunned_a:
            pen_a.append("STUN (SEM AÇÃO)")
        if resolution.was_stunned_b:
            pen_b.append("STUN (SEM AÇÃO)")

        if resolution.invalid_cooldown_a:
            pen_a.append(f"-{self.config.invalid_action_penalty:.0f} RECARGA!")
        if resolution.invalid_cooldown_b:
            pen_b.append(f"-{self.config.invalid_action_penalty:.0f} RECARGA!")

        if resolution.melee_whiff_a:
            pen_a.append("ERROU (SEM HITBOX)")
        if resolution.melee_whiff_b:
            pen_b.append("ERROU (SEM HITBOX)")

        reflected_hit_a = any(
            ev["target"] == "A" and ev["outcome"] == "REFLECT" and ev["damage"] > 0
            for ev in resolution.projectile_events
        )
        reflected_hit_b = any(
            ev["target"] == "B" and ev["outcome"] == "REFLECT" and ev["damage"] > 0
            for ev in resolution.projectile_events
        )

        if resolution.damage_to_a > 0:
            tag = "REFLETIDO!" if reflected_hit_a else "DANO!"
            pen_a.append(f"-{resolution.damage_to_a} {tag}")
        if resolution.damage_to_b > 0:
            tag = "REFLETIDO!" if reflected_hit_b else "DANO!"
            pen_b.append(f"-{resolution.damage_to_b} {tag}")

        if resolution.new_stun_a:
            pen_a.append(f"STUN! ({self.config.stun_duration}t)")
        if resolution.new_stun_b:
            pen_b.append(f"STUN! ({self.config.stun_duration}t)")

        if is_stalling and not done:
            pen_a.append(f"-{self.config.stall_penalty:.0f} STALLING!")
            pen_b.append(f"-{self.config.stall_penalty:.0f} STALLING!")

        if done:
            if winner == "DRAW":
                pen_a.append(f"{self.config.draw_reward:+.0f} EMPATE!")
                pen_b.append(f"{self.config.draw_reward:+.0f} EMPATE!")
            elif winner == "A":
                if reason == "TIME_OVER":
                    pen_a.append(f"-{self.config.timeout_stalling_penalty:.0f} STALL")
                    pen_b.append(f"{self.config.loss_reward - self.config.timeout_stalling_penalty:+.0f} DERROTA!")
                else:
                    pen_b.append(f"{self.config.loss_reward:+.0f} DERROTA!")
            elif winner == "B":
                if reason == "TIME_OVER":
                    pen_b.append(f"-{self.config.timeout_stalling_penalty:.0f} STALL")
                    pen_a.append(f"{self.config.loss_reward - self.config.timeout_stalling_penalty:+.0f} DERROTA!")
                else:
                    pen_a.append(f"{self.config.loss_reward:+.0f} DERROTA!")

        return pen_a, pen_b

    def step(
        self,
        action_a: Action | int,
        action_b: Action | int,
    ) -> tuple[int, int, float, float, bool, dict[str, Any]]:
        if self.done:
            raise RuntimeError("O episódio já terminou. Chame reset() antes de step().")

        resolution = resolve_simultaneous_turn(
            self.fighter_a,
            self.fighter_b,
            action_a,
            action_b,
            self.config,
            projectiles=self.projectiles,
            next_proj_id=self._next_proj_id,
        )
        self._next_proj_id += 2

        self.turn += 1
        self.time_remaining = max(0, self.config.max_turns - self.turn)

        made_progress = (
            resolution.damage_to_a > 0
            or resolution.damage_to_b > 0
            or resolution.distance_after < resolution.distance_before
            or "PARRY!" in resolution.events
            or "REFLECT!" in resolution.events
            or "DODGE!" in resolution.events
        )
        if made_progress:
            self.stall_turns = 0
        else:
            self.stall_turns += 1

        is_stalling = self.stall_turns >= self.config.stall_turn_threshold

        done, winner, reason = self._check_termination()

        if is_stalling and not done and "STALLING!" not in resolution.events:
            resolution.events.append("STALLING!")

        if done:
            if reason in ("TIME_OVER", "TIME_OVER_DRAW") and "TIME OVER!" not in resolution.events:
                resolution.events.append("TIME OVER!")
            if winner in ("A", "B") and "VICTORY!" not in resolution.events:
                resolution.events.append("VICTORY!")

        reward_a, reward_b = self._compute_rewards(
            resolution=resolution,
            done=done,
            winner=winner,
            reason=reason,
            is_stalling=is_stalling,
        )

        penalties_a, penalties_b = self._collect_turn_penalties(
            resolution=resolution,
            done=done,
            winner=winner,
            reason=reason,
            is_stalling=is_stalling,
        )

        self.done = done
        self.winner = winner
        self.termination_reason = reason
        self.last_resolution = resolution
        self.last_reward_a = reward_a
        self.last_reward_b = reward_b
        self.last_penalties_a = penalties_a
        self.last_penalties_b = penalties_b

        next_state_a, next_state_b = self.get_observations()

        info: dict[str, Any] = {
            "turn": self.turn,
            "time_remaining": self.time_remaining,
            "stall_turns": self.stall_turns,
            "is_stalling": is_stalling,
            "winner": winner,
            "termination_reason": reason,
            "distance": self.distance,
            "active_projectiles": len(self.projectiles),
            "resolution": resolution,
            "events": list(resolution.events),
            "penalties_a": list(penalties_a),
            "penalties_b": list(penalties_b),
            "hp_a": self.fighter_a.hp,
            "hp_b": self.fighter_b.hp,
        }
        return next_state_a, next_state_b, reward_a, reward_b, done, info
