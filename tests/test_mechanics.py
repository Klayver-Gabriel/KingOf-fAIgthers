"""Testes automatizados das mecânicas com Hitboxes AABB, projéteis viajantes e cooldowns."""

from __future__ import annotations

import itertools

from environment.config import Action, CombatConfig
from environment.mechanics import (
    FighterState,
    Projectile,
    compute_distance,
    resolve_simultaneous_turn,
)
from environment.state import ProjectileThreat, sense_incoming_projectile


def make_fighters(distance: int = 1, hp_a: int = 100, hp_b: int = 100) -> tuple[FighterState, FighterState, CombatConfig]:
    config = CombatConfig(initial_distance=distance)
    pos_a, pos_b = config.initial_positions()
    fa = FighterState(name="A", hp=hp_a, position=pos_a)
    fb = FighterState(name="B", hp=hp_b, position=pos_b)
    return fa, fb, config


def test_attack_hitbox_vs_parry_hitbox_stuns_for_two_turns() -> None:
    fa, fb, cfg = make_fighters(distance=1)
    projs: list[Projectile] = []
    res = resolve_simultaneous_turn(fa, fb, Action.ATTACK, Action.PARRY, cfg, projs)

    assert res.attack_hitbox_a is not None
    assert res.parry_hitbox_b is not None
    assert res.attack_hitbox_a.overlaps(res.parry_hitbox_b)
    assert res.damage_to_a == 0
    assert res.damage_to_b == 0
    assert fa.stun_turns == 2
    assert "PARRY!" in res.events
    assert "STUN!" in res.events

    res_t1 = resolve_simultaneous_turn(fa, fb, Action.ATTACK, Action.NEUTRAL, cfg, projs)
    assert res_t1.was_stunned_a is True
    assert res_t1.effective_action_a == Action.NEUTRAL
    assert fa.stun_turns == 1

    res_t2 = resolve_simultaneous_turn(fa, fb, Action.ATTACK, Action.NEUTRAL, cfg, projs)
    assert res_t2.was_stunned_a is True
    assert fa.stun_turns == 0

    res_t3 = resolve_simultaneous_turn(fa, fb, Action.ATTACK, Action.NEUTRAL, cfg, projs)
    assert res_t3.was_stunned_a is False
    assert res_t3.damage_to_b == cfg.attack_damage


def test_attack_has_no_cooldown_while_parry_dash_and_projectile_do() -> None:
    fa, fb, cfg = make_fighters(distance=1)
    projs: list[Projectile] = []

    # Ataque não possui cooldown: pode ser usado em turnos consecutivos
    res0 = resolve_simultaneous_turn(fa, fb, Action.ATTACK, Action.NEUTRAL, cfg, projs)
    assert res0.effective_action_a == Action.ATTACK
    assert fa.action_cooldown_remaining(Action.ATTACK) == 0
    assert res0.damage_to_b == cfg.attack_damage

    res1 = resolve_simultaneous_turn(fa, fb, Action.ATTACK, Action.NEUTRAL, cfg, projs)
    assert res1.invalid_cooldown_a is False
    assert res1.effective_action_a == Action.ATTACK
    assert res1.damage_to_b == cfg.attack_damage

    # Parry continua com cooldown de 2 turnos
    res_p0 = resolve_simultaneous_turn(fa, fb, Action.PARRY, Action.NEUTRAL, cfg, projs)
    assert res_p0.effective_action_a == Action.PARRY
    assert fa.action_cooldown_remaining(Action.PARRY) == 2

    res_p1 = resolve_simultaneous_turn(fa, fb, Action.PARRY, Action.ATTACK, cfg, projs)
    assert res_p1.invalid_cooldown_a is True
    assert res_p1.damage_to_a == cfg.attack_damage


def test_long_range_projectile_travels_without_range_limit_and_can_be_reactively_parried() -> None:
    """
    Valida que um projétil disparado de longe viaja pela arena turno a turno,
    é visto pelo defensor (Longe -> Perto/Iminente) e pode receber Parry reativo
    quando chega perto, voltando pela arena até atingir o atacante!
    """
    fa, fb, cfg = make_fighters(distance=8)
    projs: list[Projectile] = []

    # Turno 1: A dispara projétil de longe (8 un.); B fica Neutro (não precisa adivinhar Parry na hora!)
    res1 = resolve_simultaneous_turn(fa, fb, Action.PROJECTILE, Action.NEUTRAL, cfg, projs)
    assert res1.damage_to_b == 0
    assert len(projs) == 1
    assert sense_incoming_projectile(fb, "B", -1, projs, cfg) == ProjectileThreat.FAR

    # Turno 2: projétil avança pelo meio da arena; ao fim do turno já está PERTO/IMINENTE de B!
    res2 = resolve_simultaneous_turn(fa, fb, Action.NEUTRAL, Action.NEUTRAL, cfg, projs)
    assert res2.damage_to_b == 0
    assert len(projs) == 1
    assert sense_incoming_projectile(fb, "B", -1, projs, cfg) == ProjectileThreat.IMMINENT

    # Turno 3: vendo o projétil PERTO, B reage com PARRY! O projétil reflete e passa a voltar para A!
    res3 = resolve_simultaneous_turn(fa, fb, Action.NEUTRAL, Action.PARRY, cfg, projs)
    assert "PARRY!" in res3.events
    assert "REFLECT!" in res3.events
    assert fb.hp == 100
    assert len(projs) == 1
    assert projs[0].owner == "B"
    assert projs[0].vx < 0

    # Turnos seguintes: o projétil refletido cruza toda a arena de volta e atinge a Hurtbox de A!
    for _ in range(4):
        if not projs:
            break
        resolve_simultaneous_turn(fa, fb, Action.NEUTRAL, Action.NEUTRAL, cfg, projs)

    assert fa.hp == 100 - cfg.reflected_projectile_damage
    assert fb.hp == 100


def test_projectile_has_no_range_limit_across_entire_arena() -> None:
    """Mesmo na distância máxima da arena (10 unidades), o projétil cruza tudo e atinge o alvo."""
    fa, fb, cfg = make_fighters(distance=10)
    projs: list[Projectile] = []

    resolve_simultaneous_turn(fa, fb, Action.PROJECTILE, Action.NEUTRAL, cfg, projs)
    for _ in range(5):
        if not projs:
            break
        resolve_simultaneous_turn(fa, fb, Action.NEUTRAL, Action.NEUTRAL, cfg, projs)

    assert fb.hp == 100 - cfg.projectile_damage


def test_point_blank_projectile_vs_parry_reflects_immediately_without_double_reflection() -> None:
    fa, fb, cfg = make_fighters(distance=1)
    projs: list[Projectile] = []
    res = resolve_simultaneous_turn(fa, fb, Action.PROJECTILE, Action.PARRY, cfg, projs)

    assert res.damage_to_b == 0
    assert res.damage_to_a == cfg.reflected_projectile_damage
    assert fa.hp == 100 - cfg.reflected_projectile_damage
    assert "REFLECT!" in res.events


def test_reactive_dash_dodges_incoming_projectile_hitbox() -> None:
    fa, fb, cfg = make_fighters(distance=8)
    projs: list[Projectile] = []

    # A dispara; aguarda até o projétil ficar IMINENTE para B
    resolve_simultaneous_turn(fa, fb, Action.PROJECTILE, Action.NEUTRAL, cfg, projs)
    resolve_simultaneous_turn(fa, fb, Action.NEUTRAL, Action.NEUTRAL, cfg, projs)
    assert sense_incoming_projectile(fb, "B", -1, projs, cfg) == ProjectileThreat.IMMINENT

    # B executa Dash quando o projétil chega perto -> esquiva da hitbox e avança 2 unidades!
    res_dodge = resolve_simultaneous_turn(fa, fb, Action.NEUTRAL, Action.DASH, cfg, projs)
    assert res_dodge.damage_to_b == 0
    assert fb.hp == 100
    assert compute_distance(fa, fb) == 6
    assert "DODGE!" in res_dodge.events


def test_melee_attack_hitbox_requires_hurtbox_overlap() -> None:
    fa_far, fb_far, cfg = make_fighters(distance=3)
    res_far = resolve_simultaneous_turn(fa_far, fb_far, Action.ATTACK, Action.NEUTRAL, cfg, [])
    assert res_far.attack_hitbox_a is not None
    assert not res_far.attack_hitbox_a.overlaps(res_far.hurtbox_b)
    assert res_far.damage_to_b == 0
    assert res_far.melee_whiff_a is True

    fa_close, fb_close, cfg_close = make_fighters(distance=1)
    res_close = resolve_simultaneous_turn(fa_close, fb_close, Action.ATTACK, Action.NEUTRAL, cfg_close, [])
    assert res_close.attack_hitbox_a is not None
    assert res_close.attack_hitbox_a.overlaps(res_close.hurtbox_b)
    assert res_close.damage_to_b == cfg_close.attack_damage


def test_simultaneous_symmetry_across_all_25_action_pairs() -> None:
    for distance in (1, 2, 5, 8):
        for act_a, act_b in itertools.product(Action, repeat=2):
            fa1, fb1, cfg1 = make_fighters(distance=distance)
            p1: list[Projectile] = []
            res1 = resolve_simultaneous_turn(fa1, fb1, act_a, act_b, cfg1, p1)

            fa2, fb2, cfg2 = make_fighters(distance=distance)
            p2: list[Projectile] = []
            res2 = resolve_simultaneous_turn(fa2, fb2, act_b, act_a, cfg2, p2)

            assert fa1.hp == fb2.hp
            assert fb1.hp == fa2.hp
            assert fa1.stun_turns == fb2.stun_turns
            assert fb1.stun_turns == fa2.stun_turns
            assert fa1.cooldowns == fb2.cooldowns
            assert fb1.cooldowns == fa2.cooldowns
            assert res1.distance_after == res2.distance_after
            assert len(p1) == len(p2)
