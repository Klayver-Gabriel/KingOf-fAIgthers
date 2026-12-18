"""Renderizador Pygame minimalista com Hitboxes/Hurtboxes reais e frames de ação fluidos."""

from __future__ import annotations

from typing import Any

import pygame

from environment.config import (
    ACTION_NAMES,
    ACTION_SHORT_NAMES,
    COOLDOWN_ACTIONS,
    Action,
    CombatConfig,
)
from environment.game import FightingEnv
from environment.mechanics import BoundingBox, Projectile, ProjectileTrace
from environment.state import THREAT_LABELS, sense_incoming_projectile

WINDOW_WIDTH = 980
WINDOW_HEIGHT = 580

# Paleta minimalista
COL_BG = (18, 22, 31)
COL_ARENA = (26, 32, 44)
COL_STRIP = (26, 32, 44)
COL_LINE = (75, 85, 105)
COL_TEXT = (241, 245, 249)
COL_MUTED = (156, 163, 175)

COL_A = (220, 58, 58)        # Corpo Agente A
COL_B = (59, 130, 246)       # Corpo Agente B
COL_RAND = (155, 81, 224)    # Corpo Aleatório

COL_HURTBOX = (34, 197, 94)       # Verde: Hurtbox vulnerável
COL_DODGEBOX = (52, 211, 153)     # Esmeralda tracejado: Hurtbox em esquiva (Dash)
COL_HITBOX = (239, 68, 68)        # Vermelho: Hitbox ofensiva (Ataque / Projétil)
COL_PARRYBOX = (56, 189, 248)     # Azul Ciano: Hitbox de Parry
COL_REFLECT = (250, 204, 21)      # Amarelo: Projétil refletido / impacto
COL_ORANGE = (249, 115, 22)


class ArenaRenderer:
    """Desenha os quadradinhos, suas hurtboxes/hitboxes reais e animações de ação em 60 FPS."""

    def __init__(self, screen: pygame.Surface, combat_config: CombatConfig) -> None:
        self.screen = screen
        self.config = combat_config

        pygame.font.init()
        self.font_xs = pygame.font.SysFont("DejaVu Sans", 12)
        self.font_sm = pygame.font.SysFont("DejaVu Sans", 14)
        self.font_bold = pygame.font.SysFont("DejaVu Sans", 14, bold=True)
        self.font_md = pygame.font.SysFont("DejaVu Sans", 18, bold=True)
        self.font_lg = pygame.font.SysFont("DejaVu Sans", 23, bold=True)

        self.arena_rect = pygame.Rect(16, 126, WINDOW_WIDTH - 32, 332)
        self.floor_y = self.arena_rect.bottom - 42
        self.track_left = self.arena_rect.left + 84
        self.track_right = self.arena_rect.right - 84

    def arena_x(self, unit_pos: float) -> int:
        """Mapeia coordenada física da arena [0..10] para pixel X exato."""
        ratio = unit_pos / float(self.config.max_arena_distance)
        return int(round(self.track_left + ratio * (self.track_right - self.track_left)))

    def box_to_rect(self, box: BoundingBox, y_top: int, height: int) -> pygame.Rect:
        """Converte uma BoundingBox física do motor de colisão para retângulo na tela."""
        x1 = self.arena_x(box.x_min)
        x2 = self.arena_x(box.x_max)
        return pygame.Rect(min(x1, x2), y_top, max(4, abs(x2 - x1)), height)

    def _draw_translucent_box(
        self,
        rect: pygame.Rect,
        color: tuple[int, int, int],
        alpha: int = 80,
        border_width: int = 2,
        dashed: bool = False,
        tag: str | None = None,
    ) -> None:
        overlay = pygame.Surface((max(1, rect.width), max(1, rect.height)), pygame.SRCALPHA)
        overlay.fill((color[0], color[1], color[2], alpha))
        self.screen.blit(overlay, rect.topleft)

        if dashed:
            step = 8
            for dx in range(0, rect.width, step * 2):
                pygame.draw.line(
                    self.screen,
                    color,
                    (rect.left + dx, rect.top),
                    (min(rect.right, rect.left + dx + step), rect.top),
                    border_width,
                )
                pygame.draw.line(
                    self.screen,
                    color,
                    (rect.left + dx, rect.bottom),
                    (min(rect.right, rect.left + dx + step), rect.bottom),
                    border_width,
                )
            for dy in range(0, rect.height, step * 2):
                pygame.draw.line(
                    self.screen,
                    color,
                    (rect.left, rect.top + dy),
                    (rect.left, min(rect.bottom, rect.top + dy + step)),
                    border_width,
                )
                pygame.draw.line(
                    self.screen,
                    color,
                    (rect.right, rect.top + dy),
                    (rect.right, min(rect.bottom, rect.top + dy + step)),
                    border_width,
                )
        else:
            pygame.draw.rect(self.screen, color, rect, width=border_width)

        if tag and rect.width >= 26:
            t_surf = self.font_xs.render(tag, True, (255, 255, 255))
            self.screen.blit(
                t_surf,
                (rect.centerx - t_surf.get_width() // 2, rect.centery - t_surf.get_height() // 2),
            )

    def render(
        self,
        env: FightingEnv,
        agent_a: Any,
        agent_b: Any,
        mode_label: str,
        training_summary: dict[str, Any],
        checkpoints: list[dict[str, Any]],
        active_checkpoint_idx: int,
        session_stats: dict[str, int],
        anim_progress: float,
        paused: bool,
        turn_delay: float,
        pending_actions: tuple[int, int] | None = None,
        show_hitboxes: bool = True,
    ) -> None:
        self.screen.fill(COL_BG)
        self._draw_epoch_tabs(checkpoints, active_checkpoint_idx)
        self._draw_simple_hud(env, agent_b, mode_label, paused)
        self._draw_arena_with_hitboxes(env, agent_b, anim_progress, pending_actions, show_hitboxes)
        self._draw_bottom_strip(
            env=env,
            agent_b=agent_b,
            checkpoints=checkpoints,
            active_checkpoint_idx=active_checkpoint_idx,
            training_summary=training_summary,
            session_stats=session_stats,
            paused=paused,
            turn_delay=turn_delay,
            pending_actions=pending_actions,
            show_hitboxes=show_hitboxes,
        )

    def _draw_epoch_tabs(self, checkpoints: list[dict[str, Any]], active_idx: int) -> None:
        y = 10
        lbl = self.font_bold.render("Épocas salvas:", True, COL_MUTED)
        self.screen.blit(lbl, (18, y + 5))

        x = 135
        for idx, cp in enumerate(checkpoints[:9]):
            ep = int(cp.get("episode", 0))
            ep_fmt = f"{ep:,}".replace(",", ".")
            is_active = idx == active_idx
            txt = f"[{idx + 1}] {ep_fmt} ep"
            surf = self.font_bold.render(txt, True, (15, 23, 42) if is_active else COL_TEXT)
            box = pygame.Rect(x, y, surf.get_width() + 18, 26)
            pygame.draw.rect(
                self.screen,
                COL_REFLECT if is_active else COL_STRIP,
                box,
                border_radius=5,
            )
            if not is_active:
                pygame.draw.rect(self.screen, COL_LINE, box, width=1, border_radius=5)
            self.screen.blit(surf, (x + 9, y + 4))
            x += box.width + 8

    def _format_sensor_and_cd(self, fighter: Any, own_id: str, facing: int, projectiles: list[Projectile]) -> str:
        threat = sense_incoming_projectile(fighter, own_id, facing, projectiles, self.config)
        cds = " ".join(f"{ACTION_SHORT_NAMES[a]}:{fighter.action_cooldown_remaining(a)}" for a in COOLDOWN_ACTIONS)
        return f"Projétil vindo: {THREAT_LABELS[threat]}  |  Stun:{fighter.stun_turns}  |  {cds}"

    def _draw_simple_hud(
        self,
        env: FightingEnv,
        agent_b: Any,
        mode_label: str,
        paused: bool,
    ) -> None:
        y = 44
        bar_w, bar_h = 310, 20
        is_rand_b = getattr(agent_b, "is_random_agent", False)
        col_b = COL_RAND if is_rand_b else COL_B

        # Agente A (Esquerda)
        name_a = self.font_bold.render(f"{env.fighter_a.name}  ({env.fighter_a.hp} HP)", True, COL_A)
        self.screen.blit(name_a, (18, y))
        bg_a = pygame.Rect(18, y + 22, bar_w, bar_h)
        pygame.draw.rect(self.screen, COL_STRIP, bg_a)
        w_a = int(bar_w * max(0.0, env.fighter_a.hp / float(self.config.initial_hp)))
        if w_a > 0:
            pygame.draw.rect(
                self.screen,
                COL_HURTBOX if env.fighter_a.hp > 33 else COL_HITBOX,
                pygame.Rect(18, y + 22, w_a, bar_h),
            )
        pygame.draw.rect(self.screen, COL_LINE, bg_a, width=1)
        cd_a = self.font_xs.render(
            self._format_sensor_and_cd(env.fighter_a, "A", +1, env.projectiles),
            True,
            COL_MUTED,
        )
        self.screen.blit(cd_a, (18, y + 46))

        # Centro: Timer
        cx = WINDOW_WIDTH // 2
        t_col = COL_HITBOX if env.time_remaining <= 10 else (COL_REFLECT if env.time_remaining <= 20 else COL_TEXT)
        t_txt = f"TEMPO: {env.time_remaining:02d}" + (" (PAUSA)" if paused else "")
        t_surf = self.font_lg.render(t_txt, True, t_col)
        self.screen.blit(t_surf, (cx - t_surf.get_width() // 2, y + 5))

        m_surf = self.font_xs.render(mode_label, True, COL_MUTED)
        self.screen.blit(m_surf, (cx - m_surf.get_width() // 2, y + 36))

        stall_surf = self.font_xs.render(
            f"Sem combate: {env.stall_turns}/{self.config.stall_turn_threshold}  |  Projéteis no ar: {len(env.projectiles)}",
            True,
            COL_ORANGE if env.stall_turns >= self.config.stall_turn_threshold else COL_MUTED,
        )
        self.screen.blit(stall_surf, (cx - stall_surf.get_width() // 2, y + 53))

        # Agente B (Direita)
        rx = WINDOW_WIDTH - 18
        name_b = self.font_bold.render(f"{env.fighter_b.name}  ({env.fighter_b.hp} HP)", True, col_b)
        self.screen.blit(name_b, (rx - name_b.get_width(), y))
        bg_b = pygame.Rect(rx - bar_w, y + 22, bar_w, bar_h)
        pygame.draw.rect(self.screen, COL_STRIP, bg_b)
        w_b = int(bar_w * max(0.0, env.fighter_b.hp / float(self.config.initial_hp)))
        if w_b > 0:
            pygame.draw.rect(
                self.screen,
                COL_HURTBOX if env.fighter_b.hp > 33 else COL_HITBOX,
                pygame.Rect(rx - w_b, y + 22, w_b, bar_h),
            )
        pygame.draw.rect(self.screen, COL_LINE, bg_b, width=1)
        cd_b = self.font_xs.render(
            self._format_sensor_and_cd(env.fighter_b, "B", -1, env.projectiles),
            True,
            COL_MUTED,
        )
        self.screen.blit(cd_b, (rx - cd_b.get_width(), y + 46))

    def _draw_hitbox_legend(self, show_hitboxes: bool) -> None:
        y = self.arena_rect.top + 8
        x = self.arena_rect.left + 12
        status = "ON" if show_hitboxes else "OFF"
        lbl = self.font_xs.render(f"[H] Hitboxes {status}:", True, COL_MUTED)
        self.screen.blit(lbl, (x, y))
        if not show_hitboxes:
            return
        items = [
            (COL_HURTBOX, "Hurtbox"),
            (COL_HITBOX, "Hitbox Ataque/Projétil"),
            (COL_PARRYBOX, "Hitbox Parry"),
        ]
        cx = x + lbl.get_width() + 10
        for col, name in items:
            pygame.draw.rect(self.screen, col, pygame.Rect(cx, y + 3, 10, 10), width=2)
            t = self.font_xs.render(name, True, COL_MUTED)
            self.screen.blit(t, (cx + 14, y))
            cx += 14 + t.get_width() + 12

    def _draw_arena_with_hitboxes(
        self,
        env: FightingEnv,
        agent_b: Any,
        anim_progress: float,
        pending_actions: tuple[int, int] | None,
        show_hitboxes: bool,
    ) -> None:
        pygame.draw.rect(self.screen, COL_ARENA, self.arena_rect, border_radius=6)
        pygame.draw.rect(self.screen, COL_LINE, self.arena_rect, width=1, border_radius=6)
        self._draw_hitbox_legend(show_hitboxes)

        # Piso e régua de unidades 0..10
        pygame.draw.line(
            self.screen,
            COL_LINE,
            (self.arena_rect.left + 20, self.floor_y),
            (self.arena_rect.right - 20, self.floor_y),
            2,
        )
        for u in range(self.config.max_arena_distance + 1):
            ux = self.arena_x(float(u))
            pygame.draw.line(self.screen, COL_LINE, (ux, self.floor_y), (ux, self.floor_y + 6), 1)
            ul = self.font_xs.render(str(u), True, COL_MUTED)
            self.screen.blit(ul, (ux - ul.get_width() // 2, self.floor_y + 8))

        dist_lbl = self.font_xs.render(f"Distância: {env.distance} un.", True, COL_TEXT)
        self.screen.blit(dist_lbl, (WINDOW_WIDTH // 2 - dist_lbl.get_width() // 2, self.floor_y + 23))

        res = env.last_resolution
        is_decision_phase = pending_actions is not None
        p = max(0.0, min(1.0, anim_progress))
        ease = 1.0 - (1.0 - p) ** 2

        # Interpola suavemente a posição física durante os frames de AÇÃO
        if not is_decision_phase and res is not None:
            pos_a = res.pos_a_before + ease * (res.pos_a_after - res.pos_a_before)
            pos_b = res.pos_b_before + ease * (res.pos_b_after - res.pos_b_before)
        else:
            pos_a = env.fighter_a.position
            pos_b = env.fighter_b.position

        col_b = COL_RAND if getattr(agent_b, "is_random_agent", False) else COL_B

        self._draw_fighter_and_boxes(
            unit_pos=pos_a,
            pos_before=res.pos_a_before if res else pos_a,
            facing=+1,
            label="A",
            body_color=COL_A,
            fighter=env.fighter_a,
            penalties=[] if is_decision_phase else env.last_penalties_a,
            anim_progress=p,
            pending_action=Action(pending_actions[0]) if pending_actions is not None else None,
            took_damage=bool(not is_decision_phase and res and res.damage_to_a > 0),
            show_hitboxes=show_hitboxes,
        )
        self._draw_fighter_and_boxes(
            unit_pos=pos_b,
            pos_before=res.pos_b_before if res else pos_b,
            facing=-1,
            label="?" if getattr(agent_b, "is_random_agent", False) else "B",
            body_color=col_b,
            fighter=env.fighter_b,
            penalties=[] if is_decision_phase else env.last_penalties_b,
            anim_progress=p,
            pending_action=Action(pending_actions[1]) if pending_actions is not None else None,
            took_damage=bool(not is_decision_phase and res and res.damage_to_b > 0),
            show_hitboxes=show_hitboxes,
        )

        # Flash de colisão quando Attack Hitbox atinge Hurtbox ou ParryBox nos frames ativos
        if not is_decision_phase and res is not None and 0.16 <= p <= 0.76 and show_hitboxes:
            self._draw_melee_collision_sparks(res)

        # Desenha projéteis: na Fase DECISÃO mostra os projéteis parados no ar com vetor de alcance;
        # na Fase AÇÃO anima o deslocamento contínuo, colisão e reflexão!
        if is_decision_phase or res is None:
            self._draw_standing_projectiles(env.projectiles, col_b, show_hitboxes)
        else:
            self._draw_animated_projectile_traces(res.projectile_traces, p, col_b, show_hitboxes)

        self._draw_center_status(env, pending_actions)

    def _draw_fighter_and_boxes(
        self,
        unit_pos: float,
        pos_before: float,
        facing: int,
        label: str,
        body_color: tuple[int, int, int],
        fighter: Any,
        penalties: list[str],
        anim_progress: float,
        pending_action: Action | None,
        took_damage: bool,
        show_hitboxes: bool,
    ) -> None:
        is_decision = pending_action is not None
        action = fighter.last_action
        body_h = 58
        p = anim_progress

        # Pequeno deslocamento corporal de startup/lunge durante Ataque nos frames de AÇÃO
        lunge_units = 0.0
        if not is_decision and action == Action.ATTACK:
            if p < 0.16:
                lunge_units = -0.08 * facing * (p / 0.16)
            elif p < 0.72:
                lunge_units = 0.12 * facing * (1.0 - abs((p - 0.44) / 0.28))

        draw_pos = unit_pos + lunge_units
        hb = fighter.hurtbox(self.config, draw_pos)
        hb_rect = self.box_to_rect(hb, self.floor_y - body_h, body_h)

        # Rastro fantasma durante Dash nos frames de AÇÃO
        if not is_decision and action == Action.DASH and abs(unit_pos - pos_before) > 0.05 and p < 0.85:
            for frac in (0.25, 0.55):
                g_pos = pos_before + frac * (unit_pos - pos_before)
                g_rect = self.box_to_rect(fighter.hurtbox(self.config, g_pos), self.floor_y - body_h, body_h)
                pygame.draw.rect(self.screen, COL_DODGEBOX, g_rect, width=1)

        # Quadradinho base do personagem
        fill_col = (255, 255, 255) if (took_damage and 0.20 <= p <= 0.48) else body_color
        inner_rect = hb_rect.inflate(-6, -6)
        pygame.draw.rect(self.screen, fill_col, inner_rect)

        ch = self.font_md.render(label, True, (15, 23, 42) if fill_col == (255, 255, 255) else (255, 255, 255))
        self.screen.blit(ch, (inner_rect.centerx - ch.get_width() // 2, inner_rect.centery - ch.get_height() // 2))

        # Desenho explícito da HURTBOX ao redor do personagem
        if show_hitboxes:
            is_dashing_now = (not is_decision) and action == Action.DASH and p < 0.90
            if fighter.is_stunned:
                hb_col = COL_REFLECT
            elif is_dashing_now:
                hb_col = COL_DODGEBOX
            else:
                hb_col = COL_HURTBOX
            self._draw_translucent_box(
                hb_rect,
                hb_col,
                alpha=32,
                border_width=2,
                dashed=is_dashing_now,
            )

        cx = hb_rect.centerx

        # Fase 1 (DECISÃO): mostra o balão de intenção acima da cabeça antes do golpe acontecer
        if is_decision and pending_action is not None:
            dec_txt = f"Decisão: {ACTION_NAMES[pending_action]}"
            d_surf = self.font_bold.render(dec_txt, True, COL_TEXT)
            dw = d_surf.get_width() + 14
            dh = d_surf.get_height() + 6
            dx = max(self.arena_rect.left + 6, min(self.arena_rect.right - dw - 6, cx - dw // 2))
            dy = hb_rect.top - dh - 10
            d_box = pygame.Rect(dx, dy, dw, dh)
            pygame.draw.rect(self.screen, (15, 23, 42), d_box, border_radius=4)
            pygame.draw.rect(self.screen, COL_PARRYBOX, d_box, width=2, border_radius=4)
            self.screen.blit(d_surf, (dx + 7, dy + 3))
            return

        # Fase 2 (AÇÃO): desenha HITBOX de Ataque (com startup -> active -> recovery)
        if action == Action.ATTACK and 0.14 <= p <= 0.82:
            if p < 0.28:
                reach_scale = (p - 0.14) / 0.14
            elif p > 0.68:
                reach_scale = max(0.1, 1.0 - (p - 0.68) / 0.14)
            else:
                reach_scale = 1.0

            reach = self.config.attack_hitbox_reach * reach_scale
            if facing > 0:
                atk_box = BoundingBox(hb.x_max, hb.x_max + reach)
            else:
                atk_box = BoundingBox(hb.x_min - reach, hb.x_min)
            atk_rect = self.box_to_rect(atk_box, self.floor_y - body_h + 12, 34)
            if show_hitboxes:
                self._draw_translucent_box(atk_rect, COL_HITBOX, alpha=95, border_width=2, tag="ATK")
            else:
                pygame.draw.rect(self.screen, COL_REFLECT, atk_rect)

        # Fase 2 (AÇÃO): desenha HITBOX de Parry
        if action == Action.PARRY and 0.05 <= p <= 0.92:
            par_box = fighter.parry_hitbox(facing, self.config, draw_pos)
            par_rect = self.box_to_rect(par_box, self.floor_y - body_h - 3, body_h + 6)
            if show_hitboxes:
                self._draw_translucent_box(par_rect, COL_PARRYBOX, alpha=95, border_width=2, tag="PAR")
            else:
                pygame.draw.rect(self.screen, COL_PARRYBOX, par_rect, width=3)

        # Nome da ação executada
        act_lbl = self.font_xs.render(ACTION_NAMES[action], True, COL_MUTED)
        self.screen.blit(act_lbl, (cx - act_lbl.get_width() // 2, hb_rect.top - 18))

        # Penalidades flutuando em cima da cabeça
        if penalties:
            float_offset = int(14 * min(1.0, p))
            base_y = hb_rect.top - 40 - float_offset
            for idx, pen_txt in enumerate(penalties):
                is_severe = pen_txt.startswith("-") or "STUN" in pen_txt
                bg_col = (185, 28, 28) if is_severe else (161, 98, 7)
                p_surf = self.font_bold.render(pen_txt, True, (255, 255, 255))
                pw = p_surf.get_width() + 12
                ph = p_surf.get_height() + 4
                px = max(self.arena_rect.left + 6, min(self.arena_rect.right - pw - 6, cx - pw // 2))
                py = max(self.arena_rect.top + 26, base_y - idx * (ph + 4))
                pygame.draw.rect(self.screen, bg_col, pygame.Rect(px, py, pw, ph), border_radius=4)
                self.screen.blit(p_surf, (px + 6, py + 2))

    def _draw_melee_collision_sparks(self, res: Any) -> None:
        body_h = 58
        pairs = [
            (res.attack_hitbox_a, res.parry_hitbox_b or res.hurtbox_b),
            (res.attack_hitbox_b, res.parry_hitbox_a or res.hurtbox_a),
        ]
        for atk, target in pairs:
            if atk is None or target is None:
                continue
            inter = atk.intersection(target)
            if inter is not None:
                irect = self.box_to_rect(inter, self.floor_y - body_h + 10, 38)
                self._draw_translucent_box(irect, COL_REFLECT, alpha=140, border_width=2)

    def _draw_single_projectile_entity(
        self,
        unit_x: float,
        half_width: float,
        vx: float,
        owner: str,
        is_reflected: bool,
        col_b: tuple[int, int, int],
        show_hitboxes: bool,
        show_reach_preview: bool,
        row_offset: int = 0,
    ) -> None:
        y_center = self.floor_y - 30 - row_offset * 24
        box = BoundingBox(unit_x - half_width, unit_x + half_width)
        rect = self.box_to_rect(box, y_center - 12, 24)
        core_col = COL_REFLECT if is_reflected else (COL_A if owner == "A" else col_b)

        # Na fase de DECISÃO, desenha a linha pontilhada do alcance do próximo passo do projétil!
        if show_reach_preview:
            next_x = max(0.0, min(float(self.config.max_arena_distance), unit_x + vx))
            sx = self.arena_x(unit_x)
            nx = self.arena_x(next_x)
            pygame.draw.line(self.screen, core_col, (sx, y_center), (nx, y_center), 1)
            arrow_dir = 1 if vx > 0 else -1
            pygame.draw.polygon(
                self.screen,
                core_col,
                [(nx, y_center), (nx - arrow_dir * 7, y_center - 4), (nx - arrow_dir * 7, y_center + 4)],
            )

        if show_hitboxes:
            hb_col = COL_REFLECT if is_reflected else COL_HITBOX
            self._draw_translucent_box(rect, hb_col, alpha=85, border_width=2)

        cx = self.arena_x(unit_x)
        pygame.draw.circle(self.screen, core_col, (cx, y_center), 7)
        pygame.draw.circle(self.screen, (255, 255, 255), (cx, y_center), 3)

    def _draw_standing_projectiles(
        self,
        projectiles: list[Projectile],
        col_b: tuple[int, int, int],
        show_hitboxes: bool,
    ) -> None:
        for idx, proj in enumerate(projectiles):
            self._draw_single_projectile_entity(
                unit_x=proj.x,
                half_width=proj.half_width,
                vx=proj.vx,
                owner=proj.owner,
                is_reflected=proj.reflected_count > 0,
                col_b=col_b,
                show_hitboxes=show_hitboxes,
                show_reach_preview=True,
                row_offset=idx % 2,
            )

    def _draw_animated_projectile_traces(
        self,
        traces: list[ProjectileTrace],
        p: float,
        col_b: tuple[int, int, int],
        show_hitboxes: bool,
    ) -> None:
        for idx, tr in enumerate(traces):
            row = idx % 2
            y_center = self.floor_y - 30 - row * 24

            if tr.outcome == "HIT" and tr.x_contact is not None:
                if p <= 0.58:
                    t = p / 0.58
                    cur_x = tr.x_start + t * (tr.x_contact - tr.x_start)
                    self._draw_single_projectile_entity(
                        cur_x, tr.half_width, tr.vx_after, tr.owner_before, False, col_b, show_hitboxes, False, row
                    )
                else:
                    # Flash de impacto da Hitbox do projétil na Hurtbox!
                    imp_box = BoundingBox(tr.x_contact - tr.half_width, tr.x_contact + tr.half_width)
                    imp_rect = self.box_to_rect(imp_box, y_center - 16, 32)
                    self._draw_translucent_box(imp_rect, COL_REFLECT, alpha=150, border_width=2)

            elif tr.outcome in ("REFLECT", "REFLECT_HIT") and tr.x_contact is not None:
                if p <= 0.45:
                    t = p / 0.45
                    cur_x = tr.x_start + t * (tr.x_contact - tr.x_start)
                    self._draw_single_projectile_entity(
                        cur_x, tr.half_width, -tr.vx_after, tr.owner_before, False, col_b, show_hitboxes, False, row
                    )
                else:
                    t = (p - 0.45) / 0.55
                    cur_x = tr.x_contact + t * (tr.x_end - tr.x_contact)
                    if p <= 0.62:
                        # Brilho no ponto exato do ParryBox onde refletiu
                        c_box = BoundingBox(tr.x_contact - 0.2, tr.x_contact + 0.2)
                        c_rect = self.box_to_rect(c_box, y_center - 18, 36)
                        self._draw_translucent_box(c_rect, COL_PARRYBOX, alpha=140, border_width=2)
                    self._draw_single_projectile_entity(
                        cur_x, tr.half_width, tr.vx_after, tr.owner_after, True, col_b, show_hitboxes, False, row
                    )

            else:
                cur_x = tr.x_start + p * (tr.x_end - tr.x_start)
                if -0.4 <= cur_x <= float(self.config.max_arena_distance) + 0.4:
                    self._draw_single_projectile_entity(
                        cur_x,
                        tr.half_width,
                        tr.vx_after,
                        tr.owner_after,
                        tr.owner_before != tr.owner_after,
                        col_b,
                        show_hitboxes,
                        False,
                        row,
                    )

    def _draw_center_status(
        self,
        env: FightingEnv,
        pending_actions: tuple[int, int] | None = None,
    ) -> None:
        y = self.arena_rect.top + 28
        if pending_actions is not None:
            pa = ACTION_NAMES[Action(pending_actions[0])]
            pb = ACTION_NAMES[Action(pending_actions[1])]
            txt = f"[1/2 DECISÃO]  {env.fighter_a.name}: {pa}   ×   {env.fighter_b.name}: {pb}"
            surf = self.font_bold.render(txt, True, COL_PARRYBOX)
            self.screen.blit(surf, (WINDOW_WIDTH // 2 - surf.get_width() // 2, y))
            return

        if env.done:
            if env.winner == "A":
                why = "MAIOR HP" if env.termination_reason == "TIME_OVER" else "KO"
                msg = f"VITÓRIA: {env.fighter_a.name.upper()} ({why})"
                col = COL_REFLECT
            elif env.winner == "B":
                why = "MAIOR HP" if env.termination_reason == "TIME_OVER" else "KO"
                msg = f"VITÓRIA: {env.fighter_b.name.upper()} ({why})"
                col = COL_REFLECT
            else:
                msg = f"EMPATE! ({self.config.draw_reward:+.0f} PARA AMBOS)"
                col = COL_HITBOX
            surf = self.font_lg.render(msg, True, col)
            self.screen.blit(surf, (WINDOW_WIDTH // 2 - surf.get_width() // 2, y))
            return

        if env.turn > 0:
            ev_part = (
                "  ".join(env.last_resolution.events)
                if (env.last_resolution and env.last_resolution.events)
                else "Movimento / Voo"
            )
            txt = f"[2/2 AÇÃO]  {ev_part}"
            surf = self.font_md.render(txt, True, COL_REFLECT)
            self.screen.blit(surf, (WINDOW_WIDTH // 2 - surf.get_width() // 2, y))

    def _draw_bottom_strip(
        self,
        env: FightingEnv,
        agent_b: Any,
        checkpoints: list[dict[str, Any]],
        active_checkpoint_idx: int,
        training_summary: dict[str, Any],
        session_stats: dict[str, int],
        paused: bool,
        turn_delay: float,
        pending_actions: tuple[int, int] | None = None,
        show_hitboxes: bool = True,
    ) -> None:
        strip = pygame.Rect(16, 468, WINDOW_WIDTH - 32, 98)
        pygame.draw.rect(self.screen, COL_STRIP, strip, border_radius=6)
        pygame.draw.rect(self.screen, COL_LINE, strip, width=1, border_radius=6)

        if pending_actions is not None:
            pa = ACTION_NAMES[Action(pending_actions[0])]
            pb = ACTION_NAMES[Action(pending_actions[1])]
            line1 = (
                f"[DECISÃO] {env.fighter_a.name} escolheu: {pa}     |     "
                f"Turno: {env.turn + 1}/{self.config.max_turns}     |     "
                f"{env.fighter_b.name} escolheu: {pb}"
            )
        else:
            act_a = ACTION_NAMES[env.fighter_a.last_action] if env.turn > 0 else "-"
            act_b = ACTION_NAMES[env.fighter_b.last_action] if env.turn > 0 else "-"
            tag = "[AÇÃO] " if env.turn > 0 else ""
            line1 = (
                f"{tag}{env.fighter_a.name}: {act_a} (R: {env.last_reward_a:+.1f})     |     "
                f"Turno: {env.turn}/{self.config.max_turns}     |     "
                f"{env.fighter_b.name}: {act_b} (R: {env.last_reward_b:+.1f})"
            )

        cp = checkpoints[active_checkpoint_idx] if (checkpoints and 0 <= active_checkpoint_idx < len(checkpoints)) else {}
        cp_ep = int(cp.get("episode", training_summary.get("episodes_trained", 0)))
        cp_wr = float(cp.get("vs_random_win_rate_a", 0.0)) * 100.0
        cp_eps = float(cp.get("epsilon", training_summary.get("final_epsilon", 0.05)))

        is_rand_b = getattr(agent_b, "is_random_agent", False)
        policy_txt = (
            "Q-Table (ε=0) vs Aleatório (ε=1)"
            if is_rand_b
            else "Q-Table A (ε=0) vs Q-Table B (ε=0)"
        )
        score_txt = (
            f"Treinado {session_stats['wins_a']} x {session_stats['wins_b']} Aleatório"
            if is_rand_b
            else f"A {session_stats['wins_a']} x {session_stats['wins_b']} B"
        )
        line2 = (
            f"Época ativa: {cp_ep:,}".replace(",", ".")
            + f" ep. (ε treino={cp_eps:.2f} | Vitória vs Aleatório={cp_wr:.0f}%)   |   "
            f"{policy_txt}   |   Placar: {score_txt} (Emp {session_stats['draws']})"
        )

        hb_state = "ON" if show_hitboxes else "OFF"
        line3 = (
            f"[1-{min(9, max(1, len(checkpoints)))}/E] Época  |  "
            f"[H] Hitboxes:{hb_state}  |  "
            "[M] Aleatório/Self-Play  |  "
            f"[ESPAÇO] {'Play' if paused else 'Pausar'}  |  "
            "[N] Etapa  |  [R] Reset  |  "
            f"[↑/↓] {turn_delay:.2f}s  |  [ESC] Sair"
        )

        s1 = self.font_sm.render(line1, True, COL_TEXT)
        s2 = self.font_xs.render(line2, True, COL_REFLECT)
        s3 = self.font_xs.render(line3, True, COL_MUTED)

        self.screen.blit(s1, (WINDOW_WIDTH // 2 - s1.get_width() // 2, strip.y + 12))
        self.screen.blit(s2, (WINDOW_WIDTH // 2 - s2.get_width() // 2, strip.y + 42))
        self.screen.blit(s3, (WINDOW_WIDTH // 2 - s3.get_width() // 2, strip.y + 70))
