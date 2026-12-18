"""Discretização do espaço de estados (10.368 estados) com visão de projéteis e hitboxes."""

from __future__ import annotations

from enum import IntEnum
from typing import Iterable

from environment.config import NUM_STATES, Action, CombatConfig
from environment.mechanics import FighterState, Projectile, compute_distance


class DistanceBucket(IntEnum):
    """Faixas discretas de distância entre as hurtboxes dos personagens."""

    CLOSE = 0   # Próxima (<= melee_range: alcance da hitbox corpo a corpo)
    MEDIUM = 1  # Média (2 a 5 unidades)
    FAR = 2     # Distante (>= 6 unidades)


class HealthBucket(IntEnum):
    """Faixas discretas de vida."""

    LOW = 0     # Baixa (<= 1/3 da vida inicial)
    MEDIUM = 1  # Média (entre 1/3 e 2/3 da vida inicial)
    HIGH = 2    # Alta (> 2/3 da vida inicial)


class ProjectileThreat(IntEnum):
    """Percepção visual de projéteis viajando em direção à hurtbox do agente."""

    NONE = 0      # Nenhum projétil hostil vindo na direção do agente
    FAR = 1       # Projétil hostil visível aproximando-se, mas ainda longe de colidir neste turno
    IMMINENT = 2  # Projétil hostil perto: sua hitbox colidirá neste turno (momento ideal para Parry/Dash!)


DISTANCE_LABELS: dict[DistanceBucket, str] = {
    DistanceBucket.CLOSE: "Próxima",
    DistanceBucket.MEDIUM: "Média",
    DistanceBucket.FAR: "Distante",
}

HEALTH_LABELS: dict[HealthBucket, str] = {
    HealthBucket.LOW: "Baixa",
    HealthBucket.MEDIUM: "Média",
    HealthBucket.HIGH: "Alta",
}

THREAT_LABELS: dict[ProjectileThreat, str] = {
    ProjectileThreat.NONE: "Nenhum",
    ProjectileThreat.FAR: "Longe",
    ProjectileThreat.IMMINENT: "Perto!",
}


def discretize_distance(distance: int, melee_range: int = 1) -> DistanceBucket:
    if distance <= melee_range:
        return DistanceBucket.CLOSE
    if distance <= 5:
        return DistanceBucket.MEDIUM
    return DistanceBucket.FAR


def discretize_hp(hp: int, initial_hp: int = 100) -> HealthBucket:
    if initial_hp <= 0:
        raise ValueError("initial_hp deve ser positivo.")
    low_cutoff = initial_hp // 3
    medium_cutoff = (2 * initial_hp) // 3
    if hp <= low_cutoff:
        return HealthBucket.LOW
    if hp <= medium_cutoff:
        return HealthBucket.MEDIUM
    return HealthBucket.HIGH


def sense_incoming_projectile(
    own_fighter: FighterState,
    own_id: str,
    facing: int,
    projectiles: Iterable[Projectile],
    config: CombatConfig,
) -> ProjectileThreat:
    """
    Detecta projéteis hostis na arena utilizando as mesmas caixas de colisão (Hurtbox / ParryBox):
      - IMMINENT (2): a trajetória do próximo passo do projétil colidirá com a Hurtbox
                      ou ParryBox do agente neste turno (permite reagir com Parry ou Dash!).
      - FAR (1): há projétil vindo na direção do agente, mas ainda fora de colisão imediata.
      - NONE (0): nenhum projétil vindo em direção ao agente.
    """
    own_hb = own_fighter.hurtbox(config)
    own_parry = own_fighter.parry_hitbox(facing, config)
    best = ProjectileThreat.NONE

    for proj in projectiles:
        if proj.owner == own_id:
            continue
        # Verifica se o projétil está viajando na direção deste agente
        moving_toward = (
            (proj.vx < 0 and proj.x >= own_hb.x_min)
            if facing > 0
            else (proj.vx > 0 and proj.x <= own_hb.x_max)
        )
        if not moving_toward:
            continue

        swept = proj.swept_hitbox()
        if swept.overlaps(own_hb) or swept.overlaps(own_parry):
            return ProjectileThreat.IMMINENT
        best = ProjectileThreat.FAR

    return best


def encode_state(
    distance_bucket: int | DistanceBucket,
    own_hp_bucket: int | HealthBucket,
    opp_hp_bucket: int | HealthBucket,
    own_stun: bool | int,
    opp_stun: bool | int,
    own_cd_parry: bool | int,
    own_cd_dash: bool | int,
    own_cd_projectile: bool | int,
    opp_cd_parry: bool | int = False,
    incoming_proj: int | ProjectileThreat = ProjectileThreat.NONE,
) -> int:
    """
    Codifica o estado discreto sob a perspectiva do agente em [0, 5183].

    Dimensões: 3 × 3 × 3 × 2 × 2 × (2×2×2) × 2 × 3 = 5.184.
    """
    d = int(distance_bucket)
    hp_own = int(own_hp_bucket)
    hp_opp = int(opp_hp_bucket)
    proj_threat = int(incoming_proj)

    if not (0 <= d < 3 and 0 <= hp_own < 3 and 0 <= hp_opp < 3 and 0 <= proj_threat < 3):
        raise ValueError("Valores discretos fora do intervalo esperado.")

    bits = (
        1 if bool(own_stun) else 0,
        1 if bool(opp_stun) else 0,
        1 if bool(own_cd_parry) else 0,
        1 if bool(own_cd_dash) else 0,
        1 if bool(own_cd_projectile) else 0,
        1 if bool(opp_cd_parry) else 0,
    )

    idx = (d * 3 + hp_own) * 3 + hp_opp
    for bit in bits:
        idx = idx * 2 + bit
    idx = idx * 3 + proj_threat
    return idx


def decode_state(state_index: int) -> dict[str, int | str | bool]:
    """Decodifica um índice inteiro [0, 5183] de volta para seus atributos discretos."""
    if not (0 <= state_index < NUM_STATES):
        raise ValueError(f"Índice de estado inválido: {state_index}. Esperado [0, {NUM_STATES - 1}].")

    rem = state_index
    proj_threat = ProjectileThreat(rem % 3)
    rem //= 3
    opp_cd_par = rem % 2
    rem //= 2
    own_cd_prj = rem % 2
    rem //= 2
    own_cd_dsh = rem % 2
    rem //= 2
    own_cd_par = rem % 2
    rem //= 2
    st_opp = rem % 2
    rem //= 2
    st_own = rem % 2
    rem //= 2
    hp_opp = HealthBucket(rem % 3)
    rem //= 3
    hp_own = HealthBucket(rem % 3)
    rem //= 3
    dist = DistanceBucket(rem)

    return {
        "distance_bucket": int(dist),
        "distance_label": DISTANCE_LABELS[dist],
        "own_hp_bucket": int(hp_own),
        "own_hp_label": HEALTH_LABELS[hp_own],
        "opp_hp_bucket": int(hp_opp),
        "opp_hp_label": HEALTH_LABELS[hp_opp],
        "own_stun": bool(st_own),
        "opp_stun": bool(st_opp),
        "own_cd_parry": bool(own_cd_par),
        "own_cd_dash": bool(own_cd_dsh),
        "own_cd_projectile": bool(own_cd_prj),
        "opp_cd_parry": bool(opp_cd_par),
        "incoming_proj": int(proj_threat),
        "incoming_proj_label": THREAT_LABELS[proj_threat],
    }


def format_state_short(state_index: int) -> str:
    """Formata o estado discreto de forma compacta para o painel da interface."""
    d = decode_state(state_index)
    st_own = "1" if d["own_stun"] else "0"
    st_opp = "1" if d["opp_stun"] else "0"
    hp_own = str(d["own_hp_label"])[0]
    hp_opp = str(d["opp_hp_label"])[0]
    cds = "".join(
        tag
        for tag, active in (
            ("P", d["own_cd_parry"]),
            ("D", d["own_cd_dash"]),
            ("J", d["own_cd_projectile"]),
        )
        if active
    ) or "-"
    return (
        f"#{state_index:04d} Dist:{d['distance_label']} "
        f"Proj:{d['incoming_proj_label']} HP:{hp_own}/{hp_opp} St:{st_own}/{st_opp} CD:{cds}"
    )


def observe_for_agent(
    own_fighter: FighterState,
    opponent_fighter: FighterState,
    config: CombatConfig,
    projectiles: Iterable[Projectile] = (),
    own_id: str | None = None,
) -> int:
    """Gera o índice de estado [0, 5183] sob a perspectiva de `own_fighter`."""
    inferred_id = own_id if own_id is not None else ("A" if own_fighter.position <= opponent_fighter.position else "B")
    facing = +1 if own_fighter.position <= opponent_fighter.position else -1

    distance = compute_distance(own_fighter, opponent_fighter)
    dist_b = discretize_distance(distance, melee_range=config.melee_range)
    own_hp_b = discretize_hp(own_fighter.hp, initial_hp=config.initial_hp)
    opp_hp_b = discretize_hp(opponent_fighter.hp, initial_hp=config.initial_hp)
    threat = sense_incoming_projectile(own_fighter, inferred_id, facing, projectiles, config)

    return encode_state(
        distance_bucket=dist_b,
        own_hp_bucket=own_hp_b,
        opp_hp_bucket=opp_hp_b,
        own_stun=own_fighter.is_stunned,
        opp_stun=opponent_fighter.is_stunned,
        own_cd_parry=own_fighter.is_action_on_cooldown(Action.PARRY),
        own_cd_dash=own_fighter.is_action_on_cooldown(Action.DASH),
        own_cd_projectile=own_fighter.is_action_on_cooldown(Action.PROJECTILE),
        opp_cd_parry=opponent_fighter.is_action_on_cooldown(Action.PARRY),
        incoming_proj=threat,
    )
