"""Testes do espaço de estados (10.368 estados), visão de projéteis, timer e desempate."""

from __future__ import annotations

import itertools

from environment.config import NUM_STATES, Action, CombatConfig
from environment.game import FightingEnv
from environment.mechanics import Projectile
from environment.state import ProjectileThreat, decode_state, encode_state, observe_for_agent


def test_state_space_bijection_all_5184_states() -> None:
    seen: set[int] = set()
    for (
        d,
        hp_own,
        hp_opp,
        st_own,
        st_opp,
        cd_par,
        cd_dsh,
        cd_prj,
        opp_par,
        inc_proj,
    ) in itertools.product(
        range(3),
        range(3),
        range(3),
        (False, True),
        (False, True),
        (False, True),
        (False, True),
        (False, True),
        (False, True),
        range(3),
    ):
        idx = encode_state(
            d, hp_own, hp_opp, st_own, st_opp, cd_par, cd_dsh, cd_prj, opp_par, inc_proj
        )
        assert 0 <= idx < NUM_STATES
        seen.add(idx)

        decoded = decode_state(idx)
        assert decoded["distance_bucket"] == d
        assert decoded["own_hp_bucket"] == hp_own
        assert decoded["opp_hp_bucket"] == hp_opp
        assert decoded["own_stun"] is st_own
        assert decoded["opp_stun"] is st_opp
        assert decoded["own_cd_parry"] is cd_par
        assert decoded["own_cd_dash"] is cd_dsh
        assert decoded["own_cd_projectile"] is cd_prj
        assert decoded["opp_cd_parry"] is opp_par
        assert decoded["incoming_proj"] == inc_proj

    assert len(seen) == NUM_STATES == 5184


def test_perspective_inversion_and_incoming_projectile_perception() -> None:
    env = FightingEnv()
    env.reset()

    env.fighter_a.hp = 85
    env.fighter_b.hp = 20
    env.fighter_a.stun_turns = 2
    env.fighter_a.cooldowns[Action.PARRY] = 2
    # Projétil disparado por A aproximando-se de B (perto de B em x=9.0)
    env.projectiles.append(Projectile(proj_id=1, x=7.0, vx=2.5, owner="A"))

    s_a, s_b = env.get_observations()
    dec_a = decode_state(s_a)
    dec_b = decode_state(s_b)

    assert dec_a["distance_bucket"] == dec_b["distance_bucket"]
    assert dec_a["own_hp_bucket"] == dec_b["opp_hp_bucket"]
    assert dec_a["opp_hp_bucket"] == dec_b["own_hp_bucket"]
    assert dec_a["own_stun"] == dec_b["opp_stun"]
    assert dec_a["own_cd_parry"] == dec_b["opp_cd_parry"]
    # A não tem projétil vindo contra si; B enxerga o projétil IMINENTE!
    assert dec_a["incoming_proj"] == int(ProjectileThreat.NONE)
    assert dec_b["incoming_proj"] == int(ProjectileThreat.IMMINENT)


def test_simultaneous_double_ko_draw_penalizes_both_by_10() -> None:
    env = FightingEnv(CombatConfig(initial_distance=1, initial_hp=10))
    env.reset()

    _, _, r_a, r_b, done, info = env.step(Action.ATTACK, Action.ATTACK)
    assert done is True
    assert info["winner"] == "DRAW"
    assert r_a == -10.0
    assert r_b == -10.0


def test_timer_expiration_penalizes_stalling_and_tiebreaks_by_higher_hp() -> None:
    cfg_draw = CombatConfig(max_turns=6, stall_turn_threshold=3, stall_penalty=2.0)
    env_draw = FightingEnv(cfg_draw)
    env_draw.reset()

    stalling_detected = False
    r_a = r_b = 0.0
    info = {}
    for _ in range(6):
        _, _, r_a, r_b, done, info = env_draw.step(Action.NEUTRAL, Action.NEUTRAL)
        if info["is_stalling"] and not done:
            stalling_detected = True
            assert r_a == -2.0
            assert r_b == -2.0

    assert stalling_detected is True
    assert info["winner"] == "DRAW"
    assert r_a == -10.0
    assert r_b == -10.0
    assert "-10 EMPATE!" in info["penalties_a"]

    # Desempate por maior vida ao fim do timer (usando ataque a curta distância)
    cfg_hp = CombatConfig(max_turns=2, initial_distance=1, timeout_stalling_penalty=6.0)
    env_hp = FightingEnv(cfg_hp)
    env_hp.reset()
    env_hp.step(Action.ATTACK, Action.NEUTRAL)  # A=100 HP, B=90 HP
    _, _, r_a, r_b, done, info = env_hp.step(Action.NEUTRAL, Action.NEUTRAL)

    assert done is True
    assert info["winner"] == "A"
    assert info["termination_reason"] == "TIME_OVER"
    assert r_a == 14.0
    assert r_b == -26.0
