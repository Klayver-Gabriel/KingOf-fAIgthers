"""Controle da interface minimalista Pygame com suporte a troca de épocas salvas."""

from __future__ import annotations

from dataclasses import fields
import json
import time
from pathlib import Path
from typing import Any

import pygame

from agents.q_agent import QLearningAgent, RandomAgent
from environment.config import MODELS_DIR, NUM_ACTIONS, NUM_STATES, CombatConfig
from environment.game import FightingEnv
from visualization.renderer import WINDOW_HEIGHT, WINDOW_WIDTH, ArenaRenderer


def _discover_checkpoints(models_dir: Path, summary: dict[str, Any]) -> list[dict[str, Any]]:
    """Retorna a lista ordenada de checkpoints salvos durante o treinamento."""
    valid_cps: list[dict[str, Any]] = []
    for cp in summary.get("checkpoints", []):
        fa = models_dir / cp.get("agent_a_file", "")
        fb = models_dir / cp.get("agent_b_file", "")
        if fa.exists() and fb.exists():
            valid_cps.append(cp)

    if valid_cps:
        valid_cps.sort(key=lambda item: int(item.get("episode", 0)))
        return valid_cps

    # Fallback para as tabelas finais caso checkpoints intermediários não existam
    final_ev = summary.get("final_evaluation", {})
    return [
        {
            "episode": int(summary.get("episodes_trained", 0)),
            "epsilon": float(summary.get("final_epsilon", 0.05)),
            "vs_random_win_rate_a": float(final_ev.get("vs_random_win_rate_a", 0.0)),
            "vs_random_win_rate_b": float(final_ev.get("vs_random_win_rate_b", 0.0)),
            "agent_a_file": "agent_a_qtable.npy",
            "agent_b_file": "agent_b_qtable.npy",
        }
    ]


def _select_checkpoint_index(
    checkpoints: list[dict[str, Any]],
    requested_epoch: int | None,
) -> int:
    if not checkpoints or requested_epoch is None:
        return max(0, len(checkpoints) - 1)
    # Escolhe a época salva mais próxima do número de episódios pedido
    best_idx = 0
    best_diff = abs(int(checkpoints[0].get("episode", 0)) - requested_epoch)
    for idx, cp in enumerate(checkpoints):
        diff = abs(int(cp.get("episode", 0)) - requested_epoch)
        if diff < best_diff:
            best_diff = diff
            best_idx = idx
    return best_idx


def load_trained_models(
    models_dir: str | Path = MODELS_DIR,
    epoch: int | None = None,
) -> tuple[QLearningAgent, QLearningAgent, dict[str, Any], list[dict[str, Any]], int]:
    """Carrega as tabelas Q da época solicitada (ou da época final por padrão)."""
    m_dir = Path(models_dir)
    path_a = m_dir / "agent_a_qtable.npy"
    path_b = m_dir / "agent_b_qtable.npy"
    summary_path = m_dir / "training_summary.json"

    if not path_a.exists() or not path_b.exists():
        raise FileNotFoundError(
            f"Tabelas Q não encontradas em '{m_dir}'. "
            "Execute primeiro o Modo 1 (Treinamento): python main.py --mode train"
        )

    summary: dict[str, Any] = {}
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))

    checkpoints = _discover_checkpoints(m_dir, summary)
    cp_idx = _select_checkpoint_index(checkpoints, epoch)
    cp = checkpoints[cp_idx]

    agent_a = QLearningAgent(name="Agente A", num_states=NUM_STATES, num_actions=NUM_ACTIONS, epsilon=0.0)
    agent_b = QLearningAgent(name="Agente B", num_states=NUM_STATES, num_actions=NUM_ACTIONS, epsilon=0.0)
    agent_a.load(m_dir / cp["agent_a_file"])
    agent_b.load(m_dir / cp["agent_b_file"])

    return agent_a, agent_b, summary, checkpoints, cp_idx


def run_visual_simulation(
    mode: str = "demo",
    models_dir: str | Path = MODELS_DIR,
    combat_config: CombatConfig | None = None,
    turn_delay: float = 0.65,
    challenger: str = "A",
    epoch: int | None = None,
    seed: int | None = None,
    max_frames: int | None = None,
    screenshot_path: str | Path | None = None,
) -> dict[str, int]:
    """
    Executa a visualização simples no Pygame com troca de épocas ao vivo (teclas 1..5 / E):
      - mode="demo" (padrão) / "compare": Agente Treinado (ε=0) vs Agente Aleatório
      - mode="selfplay": Agente A (ε=0) vs Agente B (ε=0)
    """
    if mode not in ("demo", "compare", "selfplay"):
        raise ValueError(f"Modo visual inválido: {mode}. Use 'demo', 'compare' ou 'selfplay'.")

    m_dir = Path(models_dir)
    trained_a, trained_b, summary, checkpoints, active_cp_idx = load_trained_models(
        m_dir, epoch=epoch
    )

    if combat_config is None:
        saved_c = summary.get("combat_config")
        if isinstance(saved_c, dict):
            valid_keys = {f.name for f in fields(CombatConfig)}
            filtered = {k: v for k, v in saved_c.items() if k in valid_keys}
            cfg = CombatConfig(**filtered)
        else:
            cfg = CombatConfig()
    else:
        cfg = combat_config

    random_opponent = RandomAgent(name="Aleatório", seed=seed)
    current_mode = "selfplay" if mode == "selfplay" else "demo"

    def apply_checkpoint(new_idx: int) -> None:
        nonlocal active_cp_idx
        active_cp_idx = max(0, min(len(checkpoints) - 1, new_idx))
        cp = checkpoints[active_cp_idx]
        trained_a.load(m_dir / cp["agent_a_file"])
        trained_b.load(m_dir / cp["agent_b_file"])

    def build_matchup(active_mode: str) -> tuple[Any, Any, FightingEnv, str]:
        if active_mode == "selfplay":
            left_agent = trained_a
            right_agent = trained_b
            env_inst = FightingEnv(config=cfg, name_a="Agente A", name_b="Agente B")
            label = "Modo Self-Play (Agente A vs Agente B | ε=0)"
        else:
            chosen = trained_a if challenger.upper() == "A" else trained_b
            left_name = f"Agente {challenger.upper()}"
            left_agent = chosen
            right_agent = random_opponent
            env_inst = FightingEnv(config=cfg, name_a=left_name, name_b="Aleatório")
            label = "Demonstração (Agente Treinado vs Aleatório)"
        env_inst.reset()
        return left_agent, right_agent, env_inst, label

    pygame.init()
    try:
        screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        pygame.display.set_caption("Fighting Q-Learning — Demonstração")
        clock = pygame.time.Clock()
        renderer = ArenaRenderer(screen, cfg)

        agent_left, agent_right, env, mode_label = build_matchup(current_mode)
        session_stats = {"wins_a": 0, "wins_b": 0, "draws": 0, "rounds": 0}

        paused = False
        step_once = False
        show_hitboxes = True
        pending_actions: tuple[int, int] | None = None
        last_phase_time = time.perf_counter()
        finish_timestamp: float | None = None
        frame_count = 0
        running = True

        def reset_match_state() -> None:
            nonlocal pending_actions, finish_timestamp, last_phase_time
            env.reset()
            pending_actions = None
            finish_timestamp = None
            last_phase_time = time.perf_counter()

        def advance_phase() -> None:
            """
            Avança uma etapa visual do combate:
              1. Fase DECISÃO: agentes escolhem simultaneamente suas ações (exibidas na tela antes de aplicar).
              2. Fase AÇÃO: ambiente resolve o turno, move/ataca e exibe resultados e penalidades.
            """
            nonlocal pending_actions, finish_timestamp
            if env.done:
                return

            if pending_actions is None:
                s_a, s_b = env.get_observations()
                act_a = agent_left.select_action(s_a, training=False)
                act_b = agent_right.select_action(s_b, training=False)
                pending_actions = (act_a, act_b)
                return

            act_a, act_b = pending_actions
            pending_actions = None
            env.step(act_a, act_b)
            if env.done:
                finish_timestamp = time.perf_counter()
                session_stats["rounds"] += 1
                if env.winner == "A":
                    session_stats["wins_a"] += 1
                elif env.winner == "B":
                    session_stats["wins_b"] += 1
                else:
                    session_stats["draws"] += 1

        number_keys = [
            pygame.K_1,
            pygame.K_2,
            pygame.K_3,
            pygame.K_4,
            pygame.K_5,
            pygame.K_6,
            pygame.K_7,
            pygame.K_8,
            pygame.K_9,
        ]

        while running:
            now = time.perf_counter()

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_ESCAPE, pygame.K_q):
                        running = False
                    elif event.key == pygame.K_SPACE:
                        paused = not paused
                        last_phase_time = now
                    elif event.key in (pygame.K_n, pygame.K_RIGHT):
                        step_once = True
                    elif event.key == pygame.K_r:
                        reset_match_state()
                    elif event.key == pygame.K_h:
                        show_hitboxes = not show_hitboxes
                    elif event.key == pygame.K_m:
                        current_mode = "selfplay" if current_mode == "demo" else "demo"
                        session_stats = {"wins_a": 0, "wins_b": 0, "draws": 0, "rounds": 0}
                        agent_left, agent_right, env, mode_label = build_matchup(current_mode)
                        pending_actions = None
                        finish_timestamp = None
                        last_phase_time = now
                    elif event.key == pygame.K_e:
                        if checkpoints:
                            apply_checkpoint((active_cp_idx + 1) % len(checkpoints))
                            session_stats = {"wins_a": 0, "wins_b": 0, "draws": 0, "rounds": 0}
                            reset_match_state()
                    elif event.key in number_keys:
                        idx = number_keys.index(event.key)
                        if idx < len(checkpoints):
                            apply_checkpoint(idx)
                            session_stats = {"wins_a": 0, "wins_b": 0, "draws": 0, "rounds": 0}
                            reset_match_state()
                    elif event.key == pygame.K_UP:
                        turn_delay = max(0.12, round(turn_delay - 0.10, 2))
                    elif event.key == pygame.K_DOWN:
                        turn_delay = min(2.00, round(turn_delay + 0.10, 2))

            # Duração da fase atual: DECISÃO é mais enxuta (60% do tempo), AÇÃO mostra todos os frames de movimento/colisão
            active_phase_duration = (
                max(0.10, turn_delay * 0.60) if pending_actions is not None else max(0.12, turn_delay)
            )

            if step_once:
                if env.done:
                    reset_match_state()
                else:
                    advance_phase()
                    last_phase_time = now
                step_once = False
            elif not paused:
                if env.done:
                    if finish_timestamp is not None and (now - finish_timestamp) >= max(1.8, turn_delay * 2.5):
                        reset_match_state()
                elif (now - last_phase_time) >= active_phase_duration:
                    advance_phase()
                    last_phase_time = now

            current_duration = (
                max(0.05, turn_delay * 0.60) if pending_actions is not None else max(0.05, turn_delay)
            )
            elapsed_since_phase = now - last_phase_time
            anim_progress = max(0.0, min(1.0, elapsed_since_phase / current_duration))

            renderer.render(
                env=env,
                agent_a=agent_left,
                agent_b=agent_right,
                mode_label=mode_label,
                training_summary=summary,
                checkpoints=checkpoints,
                active_checkpoint_idx=active_cp_idx,
                session_stats=session_stats,
                anim_progress=anim_progress,
                paused=paused,
                turn_delay=turn_delay,
                pending_actions=pending_actions,
                show_hitboxes=show_hitboxes,
            )
            pygame.display.flip()
            frame_count += 1

            if max_frames is not None and frame_count >= max_frames:
                if screenshot_path is not None:
                    out_shot = Path(screenshot_path)
                    out_shot.parent.mkdir(parents=True, exist_ok=True)
                    pygame.image.save(screen, str(out_shot))
                running = False
            else:
                clock.tick(60)

        return session_stats
    finally:
        pygame.quit()
