"""Testes automatizados do Q-Learning tabular, persistência e treinamento."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from agents.q_agent import QLearningAgent, RandomAgent
from agents.training import evaluate_matchup, train_self_play
from environment.config import NUM_ACTIONS, NUM_STATES, CombatConfig, QLearningConfig


def test_q_table_dimensions_match_state_and_action_space() -> None:
    agent = QLearningAgent(name="Tester")
    assert agent.q_table.shape == (5184, 5)
    assert agent.q_table.shape == (NUM_STATES, NUM_ACTIONS)
    assert np.all(agent.q_table == 0.0)


def test_bellman_q_learning_update_equation() -> None:
    agent = QLearningAgent(alpha=0.1, gamma=0.95, epsilon=0.0, seed=7)
    s, a, r, s_next = 10, 2, 12.0, 25
    agent.q_table[s, a] = 4.0
    agent.q_table[s_next] = np.array([1.0, 5.0, 20.0, 3.0, -2.0])

    # Q(s,a) <- 4.0 + 0.1 * [12.0 + 0.95 * 20.0 - 4.0] = 4.0 + 0.1 * 27.0 = 6.7
    td_error = agent.update(s, a, r, s_next, done=False)
    assert td_error == pytest.approx(27.0)
    assert agent.q_table[s, a] == pytest.approx(6.7)

    # No estado terminal (done=True), não há valor futuro descontado
    agent.update(s, a, reward=20.0, next_state=s_next, done=True)
    # 6.7 + 0.1 * (20.0 - 6.7) = 8.03
    assert agent.q_table[s, a] == pytest.approx(8.03)


def test_epsilon_greedy_and_decay() -> None:
    agent = QLearningAgent(epsilon=1.0, epsilon_min=0.05, epsilon_decay=0.5, seed=123)
    agent.q_table[0] = np.array([-1.0, -1.0, -1.0, 99.0, -1.0])

    # Com training=False (avaliação), escolhe sempre a melhor ação (índice 3)
    for _ in range(30):
        assert agent.select_action(0, training=False) == 3
        assert agent.last_was_exploration is False

    # Decaimento respeita o limite mínimo 0.05
    for _ in range(20):
        agent.decay_epsilon()
    assert agent.epsilon == pytest.approx(0.05)


def test_save_and_load_q_table_npy(tmp_path: Path) -> None:
    agent1 = QLearningAgent(seed=42)
    agent1.q_table[123, 4] = 17.5
    agent1.q_table[0, 1] = -3.25

    saved_path = agent1.save(tmp_path / "model_a.npy")
    assert saved_path.exists()

    agent2 = QLearningAgent(seed=99)
    agent2.load(saved_path)
    assert np.array_equal(agent1.q_table, agent2.q_table)


def test_evaluation_does_not_modify_q_tables() -> None:
    cfg = CombatConfig()
    agent_a = QLearningAgent(name="A", seed=1)
    agent_b = QLearningAgent(name="B", seed=2)
    agent_a.q_table[10, 1] = 5.0
    snapshot_a = agent_a.q_table.copy()
    snapshot_b = agent_b.q_table.copy()

    stats = evaluate_matchup(agent_a, agent_b, cfg, num_episodes=20)
    assert np.array_equal(agent_a.q_table, snapshot_a)
    assert np.array_equal(agent_b.q_table, snapshot_b)
    assert 0.0 <= stats["win_rate_left"] + stats["win_rate_right"] + stats["draw_rate"] <= 1.0 + 1e-9


def test_selfplay_evaluation_with_random_opening_varies_outcomes() -> None:
    """Políticas gulosas são determinísticas; a abertura aleatória deve gerar partidas distintas."""
    cfg = CombatConfig()
    agent_a = QLearningAgent(name="A", seed=1)
    agent_b = QLearningAgent(name="B", seed=2)
    snapshot_a = agent_a.q_table.copy()

    stats = evaluate_matchup(
        agent_a, agent_b, cfg, num_episodes=60, random_opening_turns=2, seed=7
    )
    assert np.array_equal(agent_a.q_table, snapshot_a)
    assert stats["win_rate_left"] + stats["win_rate_right"] + stats["draw_rate"] == pytest.approx(1.0)
    # Com abertura aleatória o resultado deixa de ser 0%/100% fixo
    assert 0.0 < stats["win_rate_left"] < 1.0 or 0.0 < stats["draw_rate"] < 1.0


def test_short_self_play_training_creates_artifacts_and_improves_over_random(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    results_dir = tmp_path / "results"
    q_cfg = QLearningConfig(
        episodes=2500,
        eval_interval=1250,
        eval_episodes=60,
        seed=42,
    )
    out = train_self_play(
        combat_config=CombatConfig(),
        ql_config=q_cfg,
        models_dir=models_dir,
        results_dir=results_dir,
        verbose=False,
    )

    assert (models_dir / "agent_a_qtable.npy").exists()
    assert (models_dir / "agent_b_qtable.npy").exists()
    assert (models_dir / "checkpoints").is_dir()
    assert len(out["summary"]["checkpoints"]) >= 4
    assert (results_dir / "training_episodes.csv").exists()
    assert (results_dir / "periodic_evaluations.csv").exists()

    agent_a: QLearningAgent = out["agent_a"]
    rand = RandomAgent(seed=777)
    eval_stats = evaluate_matchup(agent_a, rand, CombatConfig(), num_episodes=100)
    # Após 1500 episódios, o agente treinado já deve superar claramente o agente aleatório (>70% vitórias)
    assert eval_stats["win_rate_left"] > 0.70


def test_plot_generation_and_headless_pygame_modes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from main import main
    from visualization.statistics import generate_training_plots

    models_dir = tmp_path / "models"
    results_dir = tmp_path / "results"

    # Modo 1: treinamento via CLI + geração de gráficos reais
    rc_train = main(
        [
            "--mode",
            "train",
            "--episodes",
            "200",
            "--eval-interval",
            "100",
            "--eval-episodes",
            "20",
            "--models-dir",
            str(models_dir),
            "--results-dir",
            str(results_dir),
        ]
    )
    assert rc_train == 0
    for plot_name in (
        "rewards_per_episode.png",
        "win_rates.png",
        "epsilon_decay.png",
        "training_dashboard.png",
    ):
        assert (results_dir / plot_name).exists()

    plots = generate_training_plots(results_dir=results_dir)
    assert len(plots) == 4

    # Modos 2 e 3: validação visual do Pygame com driver dummy
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")

    shot_demo = tmp_path / "demo_shot.png"
    rc_demo = main(
        [
            "--mode",
            "demo",
            "--models-dir",
            str(models_dir),
            "--turn-delay",
            "0.01",
            "--max-frames",
            "8",
            "--screenshot",
            str(shot_demo),
        ]
    )
    assert rc_demo == 0
    assert shot_demo.exists()

    shot_cmp = tmp_path / "compare_shot.png"
    rc_cmp = main(
        [
            "--mode",
            "compare",
            "--models-dir",
            str(models_dir),
            "--turn-delay",
            "0.01",
            "--max-frames",
            "8",
            "--screenshot",
            str(shot_cmp),
        ]
    )
    assert rc_cmp == 0
    assert shot_cmp.exists()

