"""Geração de gráficos reais de treinamento e avaliação com Matplotlib."""

from __future__ import annotations

import os
from pathlib import Path

# Evita avisos de cache caso ~/.config/matplotlib não seja gravável
if "MPLCONFIGDIR" not in os.environ:
    _mpl_dir = Path("/tmp/fighting_qlearning_mplconfig")
    _mpl_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(_mpl_dir)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from environment.config import RESULTS_DIR


def moving_average(values: np.ndarray, window: int) -> np.ndarray:
    """Calcula média móvel preservando o tamanho da série via pandas rolling."""
    s = pd.Series(values, dtype="float64")
    return s.rolling(window=max(1, window), min_periods=1).mean().to_numpy()


def generate_training_plots(
    results_dir: str | Path = RESULTS_DIR,
    moving_window: int | None = None,
) -> dict[str, Path]:
    """
    Lê os CSVs reais gerados pelo treinamento e produz os gráficos obrigatórios:
      1. Recompensa média por episódio (com média móvel).
      2. Taxa de vitória por janela de avaliação (self-play e vs aleatório).
      3. Decaimento do epsilon.
      4. Painel consolidado (dashboard 2x2) para apresentação.
    """
    res_path = Path(results_dir)
    episodes_csv = res_path / "training_episodes.csv"
    eval_csv = res_path / "periodic_evaluations.csv"

    if not episodes_csv.exists():
        raise FileNotFoundError(f"Arquivo de episódios não encontrado: {episodes_csv}")

    df_ep = pd.read_csv(episodes_csv)
    df_eval = pd.read_csv(eval_csv) if eval_csv.exists() else pd.DataFrame()

    total_eps = len(df_ep)
    window = moving_window or max(10, min(500, total_eps // 30 or 10))

    episodes = df_ep["episode"].to_numpy()
    reward_a_ma = moving_average(df_ep["reward_a"].to_numpy(), window)
    reward_b_ma = moving_average(df_ep["reward_b"].to_numpy(), window)
    turns_ma = moving_average(df_ep["turns"].to_numpy(), window)
    epsilons = df_ep["epsilon"].to_numpy()

    plt.rcParams.update(
        {
            "figure.facecolor": "#0f172a",
            "axes.facecolor": "#1e293b",
            "axes.edgecolor": "#475569",
            "axes.labelcolor": "#e2e8f0",
            "text.color": "#f8fafc",
            "xtick.color": "#cbd5e1",
            "ytick.color": "#cbd5e1",
            "grid.color": "#334155",
            "grid.alpha": 0.6,
            "legend.facecolor": "#0f172a",
            "legend.edgecolor": "#475569",
        }
    )

    saved_files: dict[str, Path] = {}

    # 1. Recompensa média por episódio
    fig1, ax1 = plt.subplots(figsize=(10, 5.5), dpi=140)
    ax1.plot(
        episodes,
        reward_a_ma,
        color="#f43f5e",
        linewidth=1.8,
        label=f"Agente A — Self-Play (média móvel {window} ep.)",
    )
    ax1.plot(
        episodes,
        reward_b_ma,
        color="#38bdf8",
        linewidth=1.8,
        alpha=0.85,
        label=f"Agente B — Self-Play (média móvel {window} ep.)",
    )
    if not df_eval.empty and "vs_random_avg_reward_a" in df_eval.columns:
        ax1.plot(
            df_eval["episode"],
            df_eval["vs_random_avg_reward_a"],
            color="#fbbf24",
            linewidth=2.2,
            marker="o",
            markersize=3.5,
            label="Agente A vs Aleatório (avaliação ε=0)",
        )
        ax1.plot(
            df_eval["episode"],
            df_eval["vs_random_avg_reward_b"],
            color="#34d399",
            linewidth=2.2,
            marker="s",
            markersize=3.5,
            label="Agente B vs Aleatório (avaliação ε=0)",
        )
    ax1.axhline(0.0, color="#94a3b8", linestyle="--", linewidth=1.0, alpha=0.8)
    ax1.set_title("Recompensa Média por Episódio (Self-Play Anti-Stalling e Avaliação)", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Episódio")
    ax1.set_ylabel("Recompensa Média")
    ax1.grid(True)
    ax1.legend(loc="best", fontsize=9)
    fig1.tight_layout()
    rewards_png = res_path / "rewards_per_episode.png"
    fig1.savefig(rewards_png)
    plt.close(fig1)
    saved_files["rewards"] = rewards_png

    # 2. Taxa de vitória por janela de avaliação
    fig2, ax2 = plt.subplots(figsize=(10, 5.5), dpi=140)
    if not df_eval.empty:
        eval_ep = df_eval["episode"].to_numpy()
        ax2.plot(
            eval_ep,
            df_eval["selfplay_win_rate_a"] * 100.0,
            color="#f43f5e",
            linewidth=1.8,
            linestyle="-",
            label="Vitórias Agente A (Self-Play ε=0)",
        )
        ax2.plot(
            eval_ep,
            df_eval["selfplay_win_rate_b"] * 100.0,
            color="#38bdf8",
            linewidth=1.8,
            linestyle="-",
            label="Vitórias Agente B (Self-Play ε=0)",
        )
        ax2.plot(
            eval_ep,
            df_eval["selfplay_draw_rate"] * 100.0,
            color="#94a3b8",
            linewidth=1.4,
            linestyle=":",
            label="Empates (Self-Play ε=0)",
        )
        ax2.plot(
            eval_ep,
            df_eval["vs_random_win_rate_a"] * 100.0,
            color="#fbbf24",
            linewidth=2.3,
            marker="o",
            markersize=4,
            label="Agente A vs Aleatório (ε=0)",
        )
        ax2.plot(
            eval_ep,
            df_eval["vs_random_win_rate_b"] * 100.0,
            color="#34d399",
            linewidth=2.3,
            marker="s",
            markersize=4,
            label="Agente B vs Aleatório (ε=0)",
        )
    else:
        win_a_ma = moving_average((df_ep["winner"] == "A").astype(float).to_numpy() * 100.0, window)
        win_b_ma = moving_average((df_ep["winner"] == "B").astype(float).to_numpy() * 100.0, window)
        ax2.plot(episodes, win_a_ma, color="#f43f5e", label="Vitórias Agente A (%)")
        ax2.plot(episodes, win_b_ma, color="#38bdf8", label="Vitórias Agente B (%)")

    ax2.set_ylim(-2, 104)
    ax2.set_title("Taxa de Vitória por Janela de Avaliação (ε = 0, sem atualização Q)", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Episódio de Avaliação")
    ax2.set_ylabel("Taxa de Vitória (%)")
    ax2.grid(True)
    ax2.legend(loc="best", fontsize=9)
    fig2.tight_layout()
    win_rates_png = res_path / "win_rates.png"
    fig2.savefig(win_rates_png)
    plt.close(fig2)
    saved_files["win_rates"] = win_rates_png

    # 3. Decaimento do epsilon
    fig3, ax3 = plt.subplots(figsize=(10, 5.0), dpi=140)
    ax3.plot(episodes, epsilons, color="#a78bfa", linewidth=2.2, label="Epsilon (ε)")
    ax3.axhline(
        float(epsilons.min()),
        color="#fbbf24",
        linestyle="--",
        linewidth=1.2,
        label=f"Epsilon mínimo ({epsilons.min():.2f})",
    )
    ax3.set_ylim(0.0, 1.05)
    ax3.set_title("Decaimento da Taxa de Exploração (Epsilon Decay)", fontsize=13, fontweight="bold")
    ax3.set_xlabel("Episódio")
    ax3.set_ylabel("Probabilidade de Exploração (ε)")
    ax3.grid(True)
    ax3.legend(loc="upper right", fontsize=10)
    fig3.tight_layout()
    epsilon_png = res_path / "epsilon_decay.png"
    fig3.savefig(epsilon_png)
    plt.close(fig3)
    saved_files["epsilon_decay"] = epsilon_png

    # 4. Painel consolidado (Dashboard 2x2)
    fig4, axes = plt.subplots(2, 2, figsize=(14, 9), dpi=140)
    fig4.suptitle("Fighting Q-Learning — Métricas Reais de Treinamento Multiagente", fontsize=15, fontweight="bold")

    # (0,0) Recompensas
    ax = axes[0, 0]
    ax.plot(episodes, reward_a_ma, color="#f43f5e", linewidth=1.5, label=f"A Self-Play (MM {window})")
    ax.plot(episodes, reward_b_ma, color="#38bdf8", linewidth=1.5, label=f"B Self-Play (MM {window})")
    if not df_eval.empty and "vs_random_avg_reward_a" in df_eval.columns:
        ax.plot(df_eval["episode"], df_eval["vs_random_avg_reward_a"], color="#fbbf24", linewidth=2.0, label="A vs Aleatório")
        ax.plot(df_eval["episode"], df_eval["vs_random_avg_reward_b"], color="#34d399", linewidth=2.0, label="B vs Aleatório")
    ax.axhline(0.0, color="#94a3b8", linestyle="--", linewidth=0.9)
    ax.set_title("Recompensa Média")
    ax.set_xlabel("Episódio")
    ax.set_ylabel("Recompensa")
    ax.grid(True)
    ax.legend(fontsize=8)

    # (0,1) Taxas de vitória
    ax = axes[0, 1]
    if not df_eval.empty:
        ax.plot(df_eval["episode"], df_eval["vs_random_win_rate_a"] * 100.0, color="#fbbf24", linewidth=2.0, label="A vs Aleatório (ε=0)")
        ax.plot(df_eval["episode"], df_eval["vs_random_win_rate_b"] * 100.0, color="#34d399", linewidth=2.0, label="B vs Aleatório (ε=0)")
        ax.plot(df_eval["episode"], df_eval["selfplay_win_rate_a"] * 100.0, color="#f43f5e", linewidth=1.4, alpha=0.85, label="A Self-Play (ε=0)")
        ax.plot(df_eval["episode"], df_eval["selfplay_win_rate_b"] * 100.0, color="#38bdf8", linewidth=1.4, alpha=0.85, label="B Self-Play (ε=0)")
    ax.set_ylim(-2, 104)
    ax.set_title("Taxa de Vitória em Avaliações Periódicas (%)")
    ax.set_xlabel("Episódio")
    ax.set_ylabel("Vitórias (%)")
    ax.grid(True)
    ax.legend(fontsize=8)

    # (1,0) Epsilon
    ax = axes[1, 0]
    ax.plot(episodes, epsilons, color="#a78bfa", linewidth=2.0, label="Epsilon (ε)")
    ax.set_ylim(0.0, 1.05)
    ax.set_title("Decaimento do Epsilon")
    ax.set_xlabel("Episódio")
    ax.set_ylabel("ε")
    ax.grid(True)
    ax.legend(fontsize=8)

    # (1,1) Duração média das partidas
    ax = axes[1, 1]
    ax.plot(episodes, turns_ma, color="#fb923c", linewidth=1.8, label=f"Duração média (MM {window})")
    ax.set_title("Duração Média das Partidas (Turnos)")
    ax.set_xlabel("Episódio")
    ax.set_ylabel("Turnos")
    ax.grid(True)
    ax.legend(fontsize=8)

    fig4.tight_layout(rect=(0, 0, 1, 0.96))
    dashboard_png = res_path / "training_dashboard.png"
    fig4.savefig(dashboard_png)
    plt.close(fig4)
    saved_files["dashboard"] = dashboard_png

    return saved_files
