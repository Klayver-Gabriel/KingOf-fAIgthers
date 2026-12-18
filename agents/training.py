"""Pipeline de treinamento Independent Q-Learning (self-play) e avaliação periódica."""

from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from agents.q_agent import QLearningAgent, RandomAgent
from environment.config import (
    MODELS_DIR,
    NUM_ACTIONS,
    NUM_STATES,
    RESULTS_DIR,
    CombatConfig,
    QLearningConfig,
)
from environment.game import FightingEnv


def evaluate_matchup(
    agent_left: QLearningAgent | RandomAgent,
    agent_right: QLearningAgent | RandomAgent,
    combat_config: CombatConfig,
    num_episodes: int = 100,
    random_opening_turns: int = 0,
    seed: int | None = None,
) -> dict[str, float]:
    """
    Avalia dois agentes com exploração desativada (epsilon = 0 para agentes Q)
    e SEM atualizar nenhuma tabela Q.

    `random_opening_turns`: quantidade de turnos iniciais em que ambos os lados jogam
    ações aleatórias (aberturas variadas). Como duas políticas gulosas são determinísticas,
    sem isso as N partidas seriam idênticas e a taxa de vitória só valeria 0% ou 100%.
    Após a abertura, cada agente volta a usar apenas a tabela Q (epsilon = 0).
    """
    env = FightingEnv(config=combat_config, name_a=agent_left.name, name_b=agent_right.name)
    opening_rng = np.random.default_rng(seed)
    wins_left = 0
    wins_right = 0
    draws = 0
    total_reward_left = 0.0
    total_reward_right = 0.0
    total_turns = 0

    updates_before_left = getattr(agent_left, "total_updates", 0)
    updates_before_right = getattr(agent_right, "total_updates", 0)

    for _ in range(num_episodes):
        state_a, state_b = env.reset()
        done = False
        ep_reward_a = 0.0
        ep_reward_b = 0.0

        while not done:
            if env.turn < random_opening_turns:
                act_a = int(opening_rng.integers(0, NUM_ACTIONS))
                act_b = int(opening_rng.integers(0, NUM_ACTIONS))
            else:
                act_a = agent_left.select_action(state_a, training=False)
                act_b = agent_right.select_action(state_b, training=False)
            state_a, state_b, r_a, r_b, done, info = env.step(act_a, act_b)
            ep_reward_a += r_a
            ep_reward_b += r_b

        total_reward_left += ep_reward_a
        total_reward_right += ep_reward_b
        total_turns += int(info["turn"])

        if info["winner"] == "A":
            wins_left += 1
        elif info["winner"] == "B":
            wins_right += 1
        else:
            draws += 1

    # Garantia explícita de que nenhuma tabela Q foi modificada na avaliação
    assert getattr(agent_left, "total_updates", 0) == updates_before_left
    assert getattr(agent_right, "total_updates", 0) == updates_before_right

    denom = float(max(1, num_episodes))
    return {
        "win_rate_left": wins_left / denom,
        "win_rate_right": wins_right / denom,
        "draw_rate": draws / denom,
        "avg_reward_left": total_reward_left / denom,
        "avg_reward_right": total_reward_right / denom,
        "avg_turns": total_turns / denom,
    }


def compute_checkpoint_milestones(total_episodes: int) -> list[int]:
    """
    Define épocas distintas de treinamento para salvar checkpoints e permitir
    demonstrar visualmente a evolução do comportamento dos agentes.
    """
    if total_episodes <= 0:
        return [0]
    if total_episodes >= 10_000:
        candidates = [0, 10, 30, 100, 300, 1_000, total_episodes]
    else:
        candidates = [
            0,
            max(1, total_episodes // 20),
            max(1, total_episodes // 5),
            max(1, total_episodes // 2),
            total_episodes,
        ]
    return sorted({ep for ep in candidates if 0 <= ep <= total_episodes})


def train_self_play(
    combat_config: CombatConfig | None = None,
    ql_config: QLearningConfig | None = None,
    models_dir: str | Path = MODELS_DIR,
    results_dir: str | Path = RESULTS_DIR,
    checkpoint_episodes: list[int] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """
    Executa o treinamento multiagente (Independent Q-Learning em self-play)
    sem renderização gráfica, realiza avaliações periódicas com epsilon=0
    e salva tabelas Q (.npy) e métricas reais (.csv e .json).
    """
    c_cfg = combat_config or CombatConfig()
    q_cfg = ql_config or QLearningConfig()

    models_path = Path(models_dir)
    checkpoints_path = models_path / "checkpoints"
    results_path = Path(results_dir)
    models_path.mkdir(parents=True, exist_ok=True)
    checkpoints_path.mkdir(parents=True, exist_ok=True)
    results_path.mkdir(parents=True, exist_ok=True)

    milestones = (
        sorted({ep for ep in checkpoint_episodes if 0 <= ep <= q_cfg.episodes})
        if checkpoint_episodes is not None
        else compute_checkpoint_milestones(q_cfg.episodes)
    )
    milestone_set = set(milestones)
    saved_checkpoints: list[dict[str, Any]] = []

    # Sementes independentes mas reprodutíveis a partir de q_cfg.seed
    seed_seq = np.random.SeedSequence(q_cfg.seed)
    child_seeds = seed_seq.spawn(4)

    agent_a = QLearningAgent(
        name="Agente A",
        num_states=NUM_STATES,
        num_actions=NUM_ACTIONS,
        alpha=q_cfg.alpha,
        gamma=q_cfg.gamma,
        epsilon=q_cfg.epsilon_start,
        epsilon_min=q_cfg.epsilon_min,
        epsilon_decay=q_cfg.epsilon_decay,
        seed=int(child_seeds[0].generate_state(1)[0]),
    )
    agent_b = QLearningAgent(
        name="Agente B",
        num_states=NUM_STATES,
        num_actions=NUM_ACTIONS,
        alpha=q_cfg.alpha,
        gamma=q_cfg.gamma,
        epsilon=q_cfg.epsilon_start,
        epsilon_min=q_cfg.epsilon_min,
        epsilon_decay=q_cfg.epsilon_decay,
        seed=int(child_seeds[1].generate_state(1)[0]),
    )
    eval_random_for_a = RandomAgent(
        name="Aleatório",
        seed=int(child_seeds[2].generate_state(1)[0]),
    )
    eval_random_for_b = RandomAgent(
        name="Aleatório",
        seed=int(child_seeds[3].generate_state(1)[0]),
    )

    env = FightingEnv(config=c_cfg, name_a=agent_a.name, name_b=agent_b.name)

    episode_records: list[dict[str, Any]] = []
    eval_records: list[dict[str, Any]] = []

    wins_a = 0
    wins_b = 0
    draws = 0
    start_time = time.perf_counter()

    def record_periodic_evaluation(ep_num: int) -> dict[str, Any]:
        # Self-play: aberturas aleatórias curtas para variar as partidas (ε segue 0 depois delas)
        sp = evaluate_matchup(
            agent_a,
            agent_b,
            c_cfg,
            num_episodes=q_cfg.eval_episodes,
            random_opening_turns=q_cfg.selfplay_eval_random_opening_turns,
            seed=q_cfg.seed + ep_num,
        )
        vs_rand_a = evaluate_matchup(
            agent_a, eval_random_for_a, c_cfg, num_episodes=q_cfg.eval_episodes
        )
        # Avalia B jogando na posição direita contra Aleatório na esquerda
        vs_rand_b_right = evaluate_matchup(
            eval_random_for_b, agent_b, c_cfg, num_episodes=q_cfg.eval_episodes
        )
        rec = {
            "episode": ep_num,
            "epsilon": round(agent_a.epsilon, 6),
            "selfplay_win_rate_a": round(sp["win_rate_left"], 4),
            "selfplay_win_rate_b": round(sp["win_rate_right"], 4),
            "selfplay_draw_rate": round(sp["draw_rate"], 4),
            "selfplay_avg_reward_a": round(sp["avg_reward_left"], 4),
            "selfplay_avg_reward_b": round(sp["avg_reward_right"], 4),
            "selfplay_avg_turns": round(sp["avg_turns"], 2),
            "vs_random_win_rate_a": round(vs_rand_a["win_rate_left"], 4),
            "vs_random_avg_reward_a": round(vs_rand_a["avg_reward_left"], 4),
            "vs_random_win_rate_b": round(vs_rand_b_right["win_rate_right"], 4),
            "vs_random_avg_reward_b": round(vs_rand_b_right["avg_reward_right"], 4),
        }
        eval_records.append(rec)
        return rec

    def save_epoch_checkpoint(ep_num: int, ev_rec: dict[str, Any] | None = None) -> None:
        cp_a = agent_a.save(checkpoints_path / f"ep_{ep_num:06d}_agent_a.npy")
        cp_b = agent_b.save(checkpoints_path / f"ep_{ep_num:06d}_agent_b.npy")
        if ev_rec is None and q_cfg.eval_episodes > 0:
            ev_rec = record_periodic_evaluation(ep_num)
        saved_checkpoints.append(
            {
                "episode": ep_num,
                "epsilon": round(agent_a.epsilon, 6),
                "learned_states_a": agent_a.learned_states_count,
                "learned_states_b": agent_b.learned_states_count,
                "vs_random_win_rate_a": (ev_rec or {}).get("vs_random_win_rate_a", 0.0),
                "vs_random_win_rate_b": (ev_rec or {}).get("vs_random_win_rate_b", 0.0),
                "agent_a_file": f"checkpoints/{cp_a.name}",
                "agent_b_file": f"checkpoints/{cp_b.name}",
            }
        )

    # Avaliação inicial antes do aprendizado (episódio 0) e checkpoint da época 0
    init_ev_rec: dict[str, Any] | None = None
    if q_cfg.eval_episodes > 0:
        init_ev_rec = record_periodic_evaluation(0)
    if 0 in milestone_set:
        save_epoch_checkpoint(0, init_ev_rec)

    eval_every = max(1, q_cfg.eval_interval)

    for ep in range(1, q_cfg.episodes + 1):
        state_a, state_b = env.reset()
        done = False
        ep_reward_a = 0.0
        ep_reward_b = 0.0
        ep_damage_to_b = 0
        ep_damage_to_a = 0
        current_eps = agent_a.epsilon

        while not done:
            act_a = agent_a.select_action(state_a, training=True)
            act_b = agent_b.select_action(state_b, training=True)

            next_state_a, next_state_b, r_a, r_b, done, info = env.step(act_a, act_b)

            # Atualização independente de cada tabela Q
            agent_a.update(state_a, act_a, r_a, next_state_a, done=done)
            agent_b.update(state_b, act_b, r_b, next_state_b, done=done)

            state_a = next_state_a
            state_b = next_state_b
            ep_reward_a += r_a
            ep_reward_b += r_b

            res = info["resolution"]
            ep_damage_to_b += res.damage_to_b
            ep_damage_to_a += res.damage_to_a

        winner = info["winner"]
        if winner == "A":
            wins_a += 1
        elif winner == "B":
            wins_b += 1
        else:
            draws += 1

        episode_records.append(
            {
                "episode": ep,
                "reward_a": round(ep_reward_a, 4),
                "reward_b": round(ep_reward_b, 4),
                "winner": winner,
                "turns": int(info["turn"]),
                "epsilon": round(current_eps, 6),
                "damage_a_to_b": ep_damage_to_b,
                "damage_b_to_a": ep_damage_to_a,
            }
        )

        # Decaimento gradual do epsilon ao final de cada episódio
        agent_a.decay_epsilon()
        agent_b.decay_epsilon()

        ev_for_ep: dict[str, Any] | None = None
        if q_cfg.eval_episodes > 0 and (ep % eval_every == 0 or ep == q_cfg.episodes or ep in milestone_set):
            if not eval_records or eval_records[-1]["episode"] != ep:
                ev_for_ep = record_periodic_evaluation(ep)
                if verbose and (ep % max(eval_every, q_cfg.episodes // 10 or 1) == 0 or ep == q_cfg.episodes):
                    print(
                        f"[Episódio {ep:6d}/{q_cfg.episodes}] "
                        f"ε={ev_for_ep['epsilon']:.3f} | "
                        f"Self-Play (A/B/Emp): "
                        f"{ev_for_ep['selfplay_win_rate_a']*100:5.1f}%/"
                        f"{ev_for_ep['selfplay_win_rate_b']*100:5.1f}%/"
                        f"{ev_for_ep['selfplay_draw_rate']*100:4.1f}% | "
                        f"Vitória vs Aleatório (A/B): "
                        f"{ev_for_ep['vs_random_win_rate_a']*100:5.1f}% / "
                        f"{ev_for_ep['vs_random_win_rate_b']*100:5.1f}%"
                    )
            else:
                ev_for_ep = eval_records[-1]

        if ep in milestone_set:
            save_epoch_checkpoint(ep, ev_for_ep)

    elapsed = time.perf_counter() - start_time

    # Salva tabelas Q treinadas (.npy)
    q_path_a = agent_a.save(models_path / "agent_a_qtable.npy")
    q_path_b = agent_b.save(models_path / "agent_b_qtable.npy")

    # Salva métricas por episódio em CSV
    episodes_csv_path = results_path / "training_episodes.csv"
    if episode_records:
        with episodes_csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(episode_records[0].keys()))
            writer.writeheader()
            writer.writerows(episode_records)

    # Salva avaliações periódicas em CSV
    eval_csv_path = results_path / "periodic_evaluations.csv"
    if eval_records:
        with eval_csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(eval_records[0].keys()))
            writer.writeheader()
            writer.writerows(eval_records)

    total_eps = max(1, len(episode_records))
    avg_reward_a = float(np.mean([r["reward_a"] for r in episode_records])) if episode_records else 0.0
    avg_reward_b = float(np.mean([r["reward_b"] for r in episode_records])) if episode_records else 0.0
    avg_turns = float(np.mean([r["turns"] for r in episode_records])) if episode_records else 0.0

    recent_slice = episode_records[-min(1000, len(episode_records)) :] if episode_records else []
    recent_denom = max(1, len(recent_slice))
    recent_wins_a = sum(1 for r in recent_slice if r["winner"] == "A")
    recent_wins_b = sum(1 for r in recent_slice if r["winner"] == "B")
    recent_draws = sum(1 for r in recent_slice if r["winner"] == "DRAW")

    initial_eval = eval_records[0] if eval_records else {}
    final_eval = eval_records[-1] if eval_records else {}

    summary: dict[str, Any] = {
        "episodes_trained": q_cfg.episodes,
        "elapsed_seconds": round(elapsed, 3),
        "wins_a": wins_a,
        "wins_b": wins_b,
        "draws": draws,
        "win_rate_a": round(wins_a / total_eps, 4),
        "win_rate_b": round(wins_b / total_eps, 4),
        "draw_rate": round(draws / total_eps, 4),
        "recent_1000_win_rate_a": round(recent_wins_a / recent_denom, 4),
        "recent_1000_win_rate_b": round(recent_wins_b / recent_denom, 4),
        "recent_1000_draw_rate": round(recent_draws / recent_denom, 4),
        "avg_reward_a": round(avg_reward_a, 4),
        "avg_reward_b": round(avg_reward_b, 4),
        "avg_turns": round(avg_turns, 2),
        "final_epsilon": round(agent_a.epsilon, 6),
        "learned_states_a": agent_a.learned_states_count,
        "learned_states_b": agent_b.learned_states_count,
        "nonzero_q_entries_a": int(np.count_nonzero(agent_a.q_table)),
        "nonzero_q_entries_b": int(np.count_nonzero(agent_b.q_table)),
        "initial_evaluation": initial_eval,
        "final_evaluation": final_eval,
        "checkpoints": saved_checkpoints,
        "combat_config": asdict(c_cfg),
        "q_learning_config": asdict(q_cfg),
        "artifacts": {
            "agent_a_qtable": str(q_path_a),
            "agent_b_qtable": str(q_path_b),
            "episodes_csv": str(episodes_csv_path),
            "evaluations_csv": str(eval_csv_path),
        },
    }

    summary_models_path = models_path / "training_summary.json"
    summary_results_path = results_path / "training_summary.json"
    for target in (summary_models_path, summary_results_path):
        target.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "agent_a": agent_a,
        "agent_b": agent_b,
        "summary": summary,
        "episode_records": episode_records,
        "eval_records": eval_records,
    }
