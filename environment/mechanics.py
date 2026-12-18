"""Mecânicas de combate simultâneo baseadas em Hitboxes AABB e projéteis viajantes."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

from environment.config import ACTION_NAMES, ACTIVE_ACTIONS, Action, CombatConfig


def _default_cooldowns() -> dict[Action, int]:
    return {act: 0 for act in Action}


@dataclass(frozen=True)
class BoundingBox:
    """Caixa de colisão 1D/2D (AABB horizontal na arena) para hurtboxes e hitboxes."""

    x_min: float
    x_max: float

    def overlaps(self, other: BoundingBox) -> bool:
        """Retorna True se esta caixa colide/sobrepõe outra caixa."""
        return self.x_min <= other.x_max and other.x_min <= self.x_max

    def intersection(self, other: BoundingBox) -> BoundingBox | None:
        left = max(self.x_min, other.x_min)
        right = min(self.x_max, other.x_max)
        if left <= right:
            return BoundingBox(left, right)
        return None


@dataclass
class Projectile:
    """
    Entidade física de projétil viajando pela arena sem limite de alcance.

    Continua em voo turno após turno até colidir com uma Hurtbox/ParryBox
    ou sair pelas extremidades da arena.
    """

    proj_id: int
    x: float
    vx: float
    owner: str  # "A" ou "B"
    half_width: float = 0.25
    reflected_count: int = 0

    @property
    def hitbox(self) -> BoundingBox:
        return BoundingBox(self.x - self.half_width, self.x + self.half_width)

    def swept_hitbox(self, next_x: float | None = None) -> BoundingBox:
        nx = (self.x + self.vx) if next_x is None else next_x
        return BoundingBox(
            min(self.x, nx) - self.half_width,
            max(self.x, nx) + self.half_width,
        )


@dataclass
class ProjectileTrace:
    """Trajetória física de um projétil durante um turno para animação contínua."""

    proj_id: int
    owner_before: str
    owner_after: str
    x_start: float
    x_contact: float | None
    x_end: float
    half_width: float
    vx_after: float
    outcome: str  # "FLYING", "HIT", "REFLECT", "REFLECT_HIT", "DODGE", "OUT"


@dataclass
class FighterState:
    """Estado físico, posição, recargas por ação e histórico de um personagem."""

    name: str
    hp: int
    position: float
    stun_turns: int = 0
    cooldowns: dict[Action, int] = field(default_factory=_default_cooldowns)
    last_action: Action = Action.NEUTRAL
    last_requested_action: Action = Action.NEUTRAL
    action_history: list[Action] = field(default_factory=list)

    def __post_init__(self) -> None:
        for act in Action:
            self.cooldowns.setdefault(act, 0)

    @property
    def is_stunned(self) -> bool:
        return self.stun_turns > 0

    @property
    def projectile_cooldown(self) -> int:
        return self.cooldowns.get(Action.PROJECTILE, 0)

    @projectile_cooldown.setter
    def projectile_cooldown(self, value: int) -> None:
        self.cooldowns[Action.PROJECTILE] = max(0, int(value))

    @property
    def has_cooldown(self) -> bool:
        return any(self.cooldowns.get(act, 0) > 0 for act in ACTIVE_ACTIONS)

    def is_action_on_cooldown(self, action: Action | int) -> bool:
        act = Action(int(action))
        return self.cooldowns.get(act, 0) > 0

    def action_cooldown_remaining(self, action: Action | int) -> int:
        act = Action(int(action))
        return self.cooldowns.get(act, 0)

    def action_label(self) -> str:
        return ACTION_NAMES[self.last_action]

    def hurtbox(self, config: CombatConfig, pos_override: float | None = None) -> BoundingBox:
        p = self.position if pos_override is None else pos_override
        return BoundingBox(p - config.hurtbox_half_width, p + config.hurtbox_half_width)

    def attack_hitbox(
        self,
        facing: int,
        config: CombatConfig,
        pos_override: float | None = None,
    ) -> BoundingBox:
        hb = self.hurtbox(config, pos_override)
        if facing >= 0:
            return BoundingBox(hb.x_max, hb.x_max + config.attack_hitbox_reach)
        return BoundingBox(hb.x_min - config.attack_hitbox_reach, hb.x_min)

    def parry_hitbox(
        self,
        facing: int,
        config: CombatConfig,
        pos_override: float | None = None,
    ) -> BoundingBox:
        hb = self.hurtbox(config, pos_override)
        if facing >= 0:
            return BoundingBox(hb.x_max, hb.x_max + config.parry_hitbox_reach)
        return BoundingBox(hb.x_min - config.parry_hitbox_reach, hb.x_min)


@dataclass
class TurnResolution:
    """Resultado detalhado da resolução por hitboxes de um turno."""

    requested_action_a: Action
    requested_action_b: Action
    effective_action_a: Action
    effective_action_b: Action
    was_stunned_a: bool
    was_stunned_b: bool
    invalid_cooldown_a: bool
    invalid_cooldown_b: bool
    melee_whiff_a: bool
    melee_whiff_b: bool
    damage_to_a: int
    damage_to_b: int
    new_stun_a: bool
    new_stun_b: bool
    pos_a_before: float
    pos_b_before: float
    pos_a_after: float
    pos_b_after: float
    distance_before: int
    distance_after: int
    hurtbox_a: BoundingBox
    hurtbox_b: BoundingBox
    attack_hitbox_a: BoundingBox | None = None
    attack_hitbox_b: BoundingBox | None = None
    parry_hitbox_a: BoundingBox | None = None
    parry_hitbox_b: BoundingBox | None = None
    events: list[str] = field(default_factory=list)
    projectile_events: list[dict[str, Any]] = field(default_factory=list)
    projectile_traces: list[ProjectileTrace] = field(default_factory=list)


def compute_distance(fighter_a: FighterState, fighter_b: FighterState) -> int:
    """Retorna a distância discreta inteira entre os dois personagens."""
    return int(round(abs(fighter_b.position - fighter_a.position)))


def _validate_agent_action(
    requested: Action,
    was_stunned: bool,
    cooldown_snapshot: dict[Action, int],
) -> tuple[Action, bool]:
    if was_stunned:
        return Action.NEUTRAL, False
    if requested != Action.NEUTRAL and cooldown_snapshot.get(requested, 0) > 0:
        return Action.NEUTRAL, True
    return requested, False


def _update_fighter_cooldowns(
    fighter: FighterState,
    prev_cooldowns: dict[Action, int],
    effective_action: Action,
    config: CombatConfig,
) -> None:
    for act in Action:
        prev_cd = prev_cooldowns.get(act, 0)
        fighter.cooldowns[act] = max(0, prev_cd - 1) if prev_cd > 0 else 0

    if effective_action != Action.NEUTRAL:
        cd_duration = config.get_action_cooldown(effective_action)
        if cd_duration > 0:
            fighter.cooldowns[effective_action] = cd_duration


def resolve_simultaneous_turn(
    fighter_a: FighterState,
    fighter_b: FighterState,
    action_a: Action | int,
    action_b: Action | int,
    config: CombatConfig,
    projectiles: list[Projectile] | None = None,
    next_proj_id: int = 1,
) -> TurnResolution:
    """
    Resolve um turno simultâneo usando colisões reais de Hitboxes e Hurtboxes:

    1. Pré-validação de stun e recargas individuais de cada ação.
    2. Colisão de Hitboxes corpo a corpo (Ataque vs ParryBox / Hurtbox no estado prévio).
    3. Movimentação (Dash desloca a Hurtbox e concede esquiva contra projéteis).
    4. Disparo e avanço físico dos projéteis na arena (sem limite de alcance),
       verificando colisão varrida (swept AABB) contra ParryBox e Hurtbox.
    5. Atualização de HP, recargas por ação, stun e histórico.
    """
    active_projectiles = projectiles if projectiles is not None else []

    req_a = Action(int(action_a))
    req_b = Action(int(action_b))

    pos_a_before = fighter_a.position
    pos_b_before = fighter_b.position
    dist_before = compute_distance(fighter_a, fighter_b)
    was_stunned_a = fighter_a.is_stunned
    was_stunned_b = fighter_b.is_stunned
    prev_cds_a = dict(fighter_a.cooldowns)
    prev_cds_b = dict(fighter_b.cooldowns)

    # 1. Pré-validação de stun e cooldowns
    eff_a, invalid_cd_a = _validate_agent_action(req_a, was_stunned_a, prev_cds_a)
    eff_b, invalid_cd_b = _validate_agent_action(req_b, was_stunned_b, prev_cds_b)

    damage_to_a = 0
    damage_to_b = 0
    new_stun_a = False
    new_stun_b = False
    melee_whiff_a = False
    melee_whiff_b = False
    events: list[str] = []
    projectile_events: list[dict[str, Any]] = []
    projectile_traces: list[ProjectileTrace] = []

    def add_event(tag: str) -> None:
        if tag not in events:
            events.append(tag)

    # Hitboxes/Hurtboxes antes do deslocamento para golpes corpo a corpo simultâneos
    hb_a_pre = fighter_a.hurtbox(config, pos_a_before)
    hb_b_pre = fighter_b.hurtbox(config, pos_b_before)
    atk_box_a = fighter_a.attack_hitbox(+1, config, pos_a_before) if eff_a == Action.ATTACK else None
    atk_box_b = fighter_b.attack_hitbox(-1, config, pos_b_before) if eff_b == Action.ATTACK else None
    par_box_a_pre = fighter_a.parry_hitbox(+1, config, pos_a_before) if eff_a == Action.PARRY else None
    par_box_b_pre = fighter_b.parry_hitbox(-1, config, pos_b_before) if eff_b == Action.PARRY else None

    # 2. Colisão AABB de Ataque Corpo a Corpo vs ParryBox / Hurtbox
    if atk_box_a is not None:
        if par_box_b_pre is not None and (atk_box_a.overlaps(par_box_b_pre) or atk_box_a.overlaps(hb_b_pre)):
            new_stun_a = True
            add_event("PARRY!")
            add_event("STUN!")
        elif atk_box_a.overlaps(hb_b_pre):
            damage_to_b += config.attack_damage
            add_event("HIT!")
        else:
            melee_whiff_a = True

    if atk_box_b is not None:
        if par_box_a_pre is not None and (atk_box_b.overlaps(par_box_a_pre) or atk_box_b.overlaps(hb_a_pre)):
            new_stun_b = True
            add_event("PARRY!")
            add_event("STUN!")
        elif atk_box_b.overlaps(hb_a_pre):
            damage_to_a += config.attack_damage
            add_event("HIT!")
        else:
            melee_whiff_b = True

    # 3. Movimentação (Dash simétrico sem ultrapassagem)
    gap = max(0.0, (fighter_b.position - fighter_a.position) - float(config.min_distance))
    dash_a = eff_a == Action.DASH
    dash_b = eff_b == Action.DASH

    if dash_a and dash_b:
        total_move = min(gap, 2.0 * float(config.dash_distance))
        fighter_a.position += total_move / 2.0
        fighter_b.position -= total_move / 2.0
    elif dash_a:
        fighter_a.position += min(gap, float(config.dash_distance))
    elif dash_b:
        fighter_b.position -= min(gap, float(config.dash_distance))

    fighter_a.position = max(0.0, min(float(config.max_arena_distance), fighter_a.position))
    fighter_b.position = max(0.0, min(float(config.max_arena_distance), fighter_b.position))

    pos_a_after = fighter_a.position
    pos_b_after = fighter_b.position
    hb_a_post = fighter_a.hurtbox(config, pos_a_after)
    hb_b_post = fighter_b.hurtbox(config, pos_b_after)
    par_box_a_post = fighter_a.parry_hitbox(+1, config, pos_a_after) if eff_a == Action.PARRY else None
    par_box_b_post = fighter_b.parry_hitbox(-1, config, pos_b_after) if eff_b == Action.PARRY else None

    # 4. Criação de novos projéteis e avanço físico com colisão varrida (Swept AABB)
    spawn_offset = config.hurtbox_half_width + config.projectile_half_width
    cur_id = next_proj_id

    spawned_this_turn: list[Projectile] = []
    if eff_a == Action.PROJECTILE:
        spawned_this_turn.append(
            Projectile(
                proj_id=cur_id,
                x=min(float(config.max_arena_distance), pos_a_before + spawn_offset),
                vx=float(config.projectile_speed),
                owner="A",
                half_width=config.projectile_half_width,
            )
        )
        cur_id += 1
    if eff_b == Action.PROJECTILE:
        spawned_this_turn.append(
            Projectile(
                proj_id=cur_id,
                x=max(0.0, pos_b_before - spawn_offset),
                vx=-float(config.projectile_speed),
                owner="B",
                half_width=config.projectile_half_width,
            )
        )
        cur_id += 1

    all_to_step = list(active_projectiles) + spawned_this_turn
    surviving_projectiles: list[Projectile] = []
    arena_min = -0.5
    arena_max = float(config.max_arena_distance) + 0.5

    for proj in all_to_step:
        x0 = proj.x
        x1 = x0 + proj.vx
        swept = proj.swept_hitbox(x1)
        owner_before = proj.owner

        if proj.owner == "A":
            target_eff = eff_b
            target_hb_pre, target_hb_post = hb_b_pre, hb_b_post
            target_parry = par_box_b_post
            shooter_eff = eff_a
            shooter_hb = hb_a_post
            target_id = "B"
        else:
            target_eff = eff_a
            target_hb_pre, target_hb_post = hb_a_pre, hb_a_post
            target_parry = par_box_a_post
            shooter_eff = eff_b
            shooter_hb = hb_b_post
            target_id = "A"

        # Verifica esquiva por Dash quando a trajetória cruza a hurtbox pré/pós-dash
        swept_fighter = BoundingBox(
            min(target_hb_pre.x_min, target_hb_post.x_min),
            max(target_hb_pre.x_max, target_hb_post.x_max),
        )
        if target_eff == Action.DASH and swept.overlaps(swept_fighter):
            add_event("DODGE!")
            projectile_events.append(
                {"shooter": owner_before, "target": target_id, "outcome": "DODGE", "damage": 0}
            )
            proj.x = x1
            out_of_bounds = not (arena_min <= proj.x <= arena_max)
            projectile_traces.append(
                ProjectileTrace(
                    proj_id=proj.proj_id,
                    owner_before=owner_before,
                    owner_after=proj.owner,
                    x_start=x0,
                    x_contact=None,
                    x_end=x1,
                    half_width=proj.half_width,
                    vx_after=proj.vx,
                    outcome="OUT" if out_of_bounds else "DODGE",
                )
            )
            if not out_of_bounds:
                surviving_projectiles.append(proj)
            continue

        # Verifica colisão com ParryBox do defensor -> Reflexão física!
        if target_parry is not None and (swept.overlaps(target_parry) or swept.overlaps(target_hb_post)):
            add_event("PARRY!")
            add_event("REFLECT!")
            if proj.vx > 0:
                x_contact = target_parry.x_min - proj.half_width
            else:
                x_contact = target_parry.x_max + proj.half_width

            traveled = min(abs(proj.vx), abs(x_contact - x0))
            rem = max(0.6, abs(proj.vx) - traveled)

            proj.vx = -proj.vx
            proj.owner = target_id
            proj.reflected_count += 1
            x_bounce = x_contact + math.copysign(rem, proj.vx)
            bounce_swept = BoundingBox(
                min(x_contact, x_bounce) - proj.half_width,
                max(x_contact, x_bounce) + proj.half_width,
            )

            # Se estiver a queima-roupa, o projétil refletido já atinge o emissor no mesmo turno
            # (sem poder ser refletido uma segunda vez no mesmo turno)
            if shooter_eff != Action.DASH and bounce_swept.overlaps(shooter_hb):
                dmg = config.reflected_projectile_damage
                if owner_before == "A":
                    damage_to_a += dmg
                else:
                    damage_to_b += dmg
                add_event("HIT!")
                projectile_events.append(
                    {"shooter": owner_before, "target": owner_before, "outcome": "REFLECT", "damage": dmg}
                )
                hit_x = shooter_hb.x_max + proj.half_width if proj.vx < 0 else shooter_hb.x_min - proj.half_width
                projectile_traces.append(
                    ProjectileTrace(
                        proj_id=proj.proj_id,
                        owner_before=owner_before,
                        owner_after=proj.owner,
                        x_start=x0,
                        x_contact=x_contact,
                        x_end=hit_x,
                        half_width=proj.half_width,
                        vx_after=proj.vx,
                        outcome="REFLECT_HIT",
                    )
                )
            else:
                # À distância, o projétil refletido permanece vivo na arena viajando de volta!
                proj.x = x_bounce
                projectile_events.append(
                    {"shooter": owner_before, "target": owner_before, "outcome": "REFLECT_FLYING", "damage": 0}
                )
                out_of_bounds = not (arena_min <= proj.x <= arena_max)
                projectile_traces.append(
                    ProjectileTrace(
                        proj_id=proj.proj_id,
                        owner_before=owner_before,
                        owner_after=proj.owner,
                        x_start=x0,
                        x_contact=x_contact,
                        x_end=x_bounce,
                        half_width=proj.half_width,
                        vx_after=proj.vx,
                        outcome="REFLECT",
                    )
                )
                if not out_of_bounds:
                    surviving_projectiles.append(proj)
            continue

        # Verifica colisão direta com a Hurtbox do alvo
        if swept.overlaps(target_hb_post):
            dmg = (
                config.reflected_projectile_damage
                if proj.reflected_count > 0
                else config.projectile_damage
            )
            if target_id == "A":
                damage_to_a += dmg
            else:
                damage_to_b += dmg
            add_event("HIT!")
            outcome_tag = "REFLECT" if proj.reflected_count > 0 else "HIT"
            projectile_events.append(
                {"shooter": proj.owner, "target": target_id, "outcome": outcome_tag, "damage": dmg}
            )
            x_hit = (
                target_hb_post.x_min - proj.half_width
                if proj.vx > 0
                else target_hb_post.x_max + proj.half_width
            )
            projectile_traces.append(
                ProjectileTrace(
                    proj_id=proj.proj_id,
                    owner_before=owner_before,
                    owner_after=proj.owner,
                    x_start=x0,
                    x_contact=x_hit,
                    x_end=x_hit,
                    half_width=proj.half_width,
                    vx_after=proj.vx,
                    outcome="HIT",
                )
            )
            continue

        # Sem colisão neste turno: continua viajando pela arena sem limite de alcance
        proj.x = x1
        out_of_bounds = not (arena_min <= proj.x <= arena_max)
        projectile_traces.append(
            ProjectileTrace(
                proj_id=proj.proj_id,
                owner_before=owner_before,
                owner_after=proj.owner,
                x_start=x0,
                x_contact=None,
                x_end=x1,
                half_width=proj.half_width,
                vx_after=proj.vx,
                outcome="OUT" if out_of_bounds else "FLYING",
            )
        )
        if not out_of_bounds:
            surviving_projectiles.append(proj)

    active_projectiles.clear()
    active_projectiles.extend(surviving_projectiles)

    # 5. Aplicação de dano e atualização de recargas por ação, stun e histórico
    fighter_a.hp = max(0, fighter_a.hp - damage_to_a)
    fighter_b.hp = max(0, fighter_b.hp - damage_to_b)

    _update_fighter_cooldowns(fighter_a, prev_cds_a, eff_a, config)
    _update_fighter_cooldowns(fighter_b, prev_cds_b, eff_b, config)

    if new_stun_a:
        fighter_a.stun_turns = config.stun_duration
    elif was_stunned_a:
        fighter_a.stun_turns = max(0, fighter_a.stun_turns - 1)

    if new_stun_b:
        fighter_b.stun_turns = config.stun_duration
    elif was_stunned_b:
        fighter_b.stun_turns = max(0, fighter_b.stun_turns - 1)

    fighter_a.last_requested_action = req_a
    fighter_b.last_requested_action = req_b
    fighter_a.last_action = eff_a
    fighter_b.last_action = eff_b
    fighter_a.action_history.append(eff_a)
    fighter_b.action_history.append(eff_b)

    dist_after = compute_distance(fighter_a, fighter_b)

    return TurnResolution(
        requested_action_a=req_a,
        requested_action_b=req_b,
        effective_action_a=eff_a,
        effective_action_b=eff_b,
        was_stunned_a=was_stunned_a,
        was_stunned_b=was_stunned_b,
        invalid_cooldown_a=invalid_cd_a,
        invalid_cooldown_b=invalid_cd_b,
        melee_whiff_a=melee_whiff_a,
        melee_whiff_b=melee_whiff_b,
        damage_to_a=damage_to_a,
        damage_to_b=damage_to_b,
        new_stun_a=new_stun_a,
        new_stun_b=new_stun_b,
        pos_a_before=pos_a_before,
        pos_b_before=pos_b_before,
        pos_a_after=pos_a_after,
        pos_b_after=pos_b_after,
        distance_before=dist_before,
        distance_after=dist_after,
        hurtbox_a=hb_a_post,
        hurtbox_b=hb_b_post,
        attack_hitbox_a=atk_box_a,
        attack_hitbox_b=atk_box_b,
        parry_hitbox_a=par_box_a_post,
        parry_hitbox_b=par_box_b_post,
        events=events,
        projectile_events=projectile_events,
        projectile_traces=projectile_traces,
    )
