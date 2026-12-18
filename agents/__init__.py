"""Pacote dos agentes de aprendizado por reforço e pipeline de treinamento."""

from agents.q_agent import QLearningAgent, RandomAgent
from agents.training import evaluate_matchup, train_self_play

__all__ = [
    "QLearningAgent",
    "RandomAgent",
    "evaluate_matchup",
    "train_self_play",
]
