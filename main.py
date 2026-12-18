"""Ponto de entrada principal do projeto Fighting Q-Learning."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from environment.config import MODELS_DIR, NUM_STATES, RESULTS_DIR, CombatConfig, QLearningConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fighting Q-Learning — Ambiente de Aprendizado por Reforço Multiagente",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        choices=("train", "demo", "compare", "selfplay"),
        default="demo",
        help=(
            "Modo de execução: "
            "'train' (treinamento headless + gráficos), "
            "'demo' (padrão: Agente Treinado ε=0 vs Agente Aleatório no Pygame), "
            "'selfplay' (Agente A vs Agente B no Pygame), "
            "'compare' (alias para 'demo')."
        ),
    )
    parser.add_argument("--episodes", type=int, default=30_000, help="Quantidade de episódios de treinamento.")
    parser.add_argument("--seed", type=int, default=42, help="Semente aleatória para reprodutibilidade.")
    parser.add_argument("--alpha", type=float, default=0.1, help="Taxa de aprendizado (learning rate α).")
    parser.add_argument("--gamma", type=float, default=0.95, help="Fator de desconto (discount factor γ).")
    parser.add_argument("--epsilon-start", type=float, default=1.0, help="Epsilon inicial de exploração.")
    parser.add_argument("--epsilon-min", type=float, default=0.05, help="Epsilon mínimo.")
    parser.add_argument("--epsilon-decay", type=float, default=0.9985, help="Fator de decaimento do epsilon por episódio.")
    parser.add_argument("--eval-interval", type=int, default=1_000, help="Intervalo de episódios entre avaliações periódicas (ε=0).")
    parser.add_argument("--eval-episodes", type=int, default=300, help="Partidas por janela de avaliação periódica.")
    parser.add_argument("--turn-delay", type=float, default=0.60, help="Duração em segundos de cada turno na visualização Pygame.")
    parser.add_argument("--challenger", choices=("A", "B"), default="A", help="Agente treinado usado no modo 'compare'.")
    parser.add_argument("--epoch", type=int, default=None, help="Carrega o checkpoint salvo mais próximo desse episódio (ex.: 0, 10, 30, 100, 300, 1000, 30000).")
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR, help="Diretório para salvar/carregar tabelas Q (.npy).")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR, help="Diretório para salvar métricas e gráficos.")
    parser.add_argument("--no-plots", action="store_true", help="Não gerar gráficos Matplotlib ao final do treinamento.")
    parser.add_argument("--max-frames", type=int, default=None, help="Encerra a janela Pygame após N quadros (útil para testes automatizados).")
    parser.add_argument("--screenshot", type=Path, default=None, help="Salva captura de tela PNG ao atingir --max-frames.")
    return parser


def run_training_mode(args: argparse.Namespace) -> int:
    """Executa o Modo 1 (Treinamento) sem inicializar o Pygame."""
    from agents.training import train_self_play
    from visualization.statistics import generate_training_plots

    combat_cfg = CombatConfig()
    ql_cfg = QLearningConfig(
        alpha=args.alpha,
        gamma=args.gamma,
        epsilon_start=args.epsilon_start,
        epsilon_min=args.epsilon_min,
        epsilon_decay=args.epsilon_decay,
        episodes=args.episodes,
        eval_interval=args.eval_interval,
        eval_episodes=args.eval_episodes,
        seed=args.seed,
    )

    print("=" * 74)
    print("FIGHTING Q-LEARNING — MODO 1: TREINAMENTO MULTIAGENTE (SELF-PLAY HEADLESS)")
    print("=" * 74)
    print(
        f"Episódios: {ql_cfg.episodes} | α={ql_cfg.alpha} | γ={ql_cfg.gamma} | "
        f"ε: {ql_cfg.epsilon_start} -> {ql_cfg.epsilon_min} (decay={ql_cfg.epsilon_decay}) | seed={ql_cfg.seed}"
    )

    result = train_self_play(
        combat_config=combat_cfg,
        ql_config=ql_cfg,
        models_dir=args.models_dir,
        results_dir=args.results_dir,
        verbose=True,
    )
    summary = result["summary"]

    print("-" * 74)
    print(f"Treinamento concluído em {summary['elapsed_seconds']:.2f}s!")
    print(
        f"Resultados acumulados ({summary['episodes_trained']} ep.): "
        f"Vitórias A = {summary['wins_a']} ({summary['win_rate_a']*100:.1f}%) | "
        f"Vitórias B = {summary['wins_b']} ({summary['win_rate_b']*100:.1f}%) | "
        f"Empates = {summary['draws']} ({summary['draw_rate']*100:.1f}%)"
    )
    print(
        f"Duração média das lutas: {summary['avg_turns']:.1f} turnos | "
        f"Estados aprendidos (A/B): {summary['learned_states_a']}/{NUM_STATES} e {summary['learned_states_b']}/{NUM_STATES}"
    )

    init_ev = summary.get("initial_evaluation", {})
    fin_ev = summary.get("final_evaluation", {})
    if init_ev and fin_ev:
        print(
            f"Evolução contra Agente Aleatório (ε=0): "
            f"Agente A {init_ev.get('vs_random_win_rate_a', 0)*100:.1f}% -> "
            f"{fin_ev.get('vs_random_win_rate_a', 0)*100:.1f}% "
            f"(R médio: {fin_ev.get('vs_random_avg_reward_a', 0):+.1f}) | "
            f"Agente B {init_ev.get('vs_random_win_rate_b', 0)*100:.1f}% -> "
            f"{fin_ev.get('vs_random_win_rate_b', 0)*100:.1f}% "
            f"(R médio: {fin_ev.get('vs_random_avg_reward_b', 0):+.1f})"
        )

    cps = summary.get("checkpoints", [])
    if cps:
        ep_list = ", ".join(str(cp["episode"]) for cp in cps)
        print(f"Checkpoints de épocas salvos em {args.models_dir / 'checkpoints'}: [{ep_list}]")
    print(f"Tabelas Q finais salvas em: {args.models_dir}")
    print(f"Métricas CSV/JSON salvas em: {args.results_dir}")

    if not args.no_plots and ql_cfg.episodes > 0:
        plots = generate_training_plots(results_dir=args.results_dir)
        print("Gráficos gerados com sucesso:")
        for name, path in plots.items():
            print(f"  - {name}: {path}")

    print("=" * 74)
    return 0


def run_visual_mode(args: argparse.Namespace) -> int:
    """Executa o Modo 2 (Demonstração) ou Modo 3 (Comparação) com Pygame."""
    from visualization.interface import run_visual_simulation

    try:
        run_visual_simulation(
            mode=args.mode,
            models_dir=args.models_dir,
            turn_delay=args.turn_delay,
            challenger=args.challenger,
            epoch=args.epoch,
            seed=None if args.max_frames is None else args.seed,
            max_frames=args.max_frames,
            screenshot_path=args.screenshot,
        )
    except FileNotFoundError as exc:
        print(f"[ERRO] {exc}", file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.mode == "train":
        return run_training_mode(args)
    return run_visual_mode(args)


if __name__ == "__main__":
    raise SystemExit(main())
