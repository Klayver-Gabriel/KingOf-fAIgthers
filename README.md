# Fighting Q-Learning

Implementação de Aprendizado por Reforço tabular aplicada a um jogo de luta 2D por turnos simultâneos. O projeto usa dois agentes independentes treinados por self-play, sem redes neurais.

---

## 1. Requisitos e Instalação

- **Python 3.11+**
- Dependências listadas em `requirements.txt`: `numpy`, `pygame`, `matplotlib`, `pandas` e `pytest`.

Crie o ambiente virtual e instale as dependências a partir do diretório do projeto:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

---

## 2. Modos de Execução

Todos os modos são iniciados por `main.py`.

### Treinamento

Executa o treinamento headless, realiza avaliações periódicas e salva tabelas Q, métricas e gráficos:

```bash
python main.py --mode train --episodes 30000 --seed 42
```

Hiperparâmetros opcionais:

```bash
python main.py --mode train \
  --episodes 30000 \
  --alpha 0.1 \
  --gamma 0.95 \
  --epsilon-start 1.0 \
  --epsilon-min 0.05 \
  --epsilon-decay 0.998 \
  --eval-interval 1000 \
  --seed 42
```

### Demonstração

Carrega um agente treinado com $\epsilon = 0$ e enfrenta um agente aleatório no Pygame:

```bash
python main.py --mode demo
```

Também é possível abrir diretamente uma época de checkpoint:

```bash
python main.py --mode demo --epoch 100
```

Épocas disponíveis: `0`, `10`, `30`, `100`, `300`, `1000` e `30000`.

### Self-play

Executa os agentes A e B treinados entre si:

```bash
python main.py --mode selfplay
```

### Controles

| Tecla | Função |
|---|---|
| `1` a `7` ou `E` | Troca entre os checkpoints disponíveis |
| `H` | Ativa ou desativa hitboxes e hurtboxes |
| `ESPAÇO` | Pausa ou continua a partida |
| `N` ou `→` | Avança uma etapa visual |
| `M` | Alterna entre demonstração e self-play |
| `R` | Reinicia a partida |
| `↑` / `↓` | Ajusta a velocidade dos turnos |
| `ESC` ou `Q` | Fecha a janela |

---

## 3. Mecânicas de Combate

### Ações

| Índice | Ação | Cooldown | Comportamento |
|---:|---|---:|---|
| `0` | Neutro | `0` turnos | Não se move nem ataca |
| `1` | Ataque | `0` turnos | Causa `10 HP` de dano em alcance corpo a corpo |
| `2` | Parry | `2` turnos | Anula ataques próximos, causa stun e reflete projéteis |
| `3` | Dash | `1` turno | Move até `2` unidades e pode evitar projéteis |
| `4` | Projétil | `2` turnos | Dispara um projétil que causa `8 HP` ao colidir |

### Resolução dos Turnos

Os agentes escolhem suas ações simultaneamente. Cada turno é resolvido nesta ordem:

1. Aplicam-se stun e cooldowns; ações indisponíveis são convertidas em Neutro.
2. Resolvem-se ataques, defesas e projéteis.
3. Resolve-se o movimento por Dash.
4. Atualizam-se timer, stalling e condição de término.

A partida termina após `60` turnos. O desempate considera a vida restante. Após `4` turnos consecutivos sem dano ou aproximação, ambos os agentes recebem uma penalidade de stalling.

---

## 4. Aprendizado por Reforço

### Espaço de Estados

Cada agente usa uma perspectiva própria, invertendo os atributos de atacante e defensor quando necessário.

- Distância: `3` valores
- Vida própria: `3` valores
- Vida adversária: `3` valores
- Stun próprio e adversário: `2 × 2`
- Cooldowns próprios de Parry, Dash e Projétil: `2^3 = 8`
- Cooldown de Parry adversário: `2` valores
- Percepção de projétil: `3` valores

O espaço contém `5184` estados:

$$
3 \times 3 \times 3 \times 2 \times 2 \times 8 \times 2 \times 3 = 5184
$$

Cada estado possui `5` ações possíveis, formando uma tabela $Q \in \mathbb{R}^{5184 \times 5}$.

### Atualização Q-Learning

$$
Q(s,a) \leftarrow Q(s,a) + \alpha \left[r + \gamma \max_{a'}Q(s',a') - Q(s,a)\right]
$$

As recompensas combinam dano causado e recebido, termos terminais, cooldown inválido e stalling:

$$
R_i = (\text{Dano causado} - \text{Dano recebido}) + R_{terminal,i} - P_{cooldown,i} - P_{stalling}
$$

Recompensas terminais: `+20` por vitória por KO, `-20` por derrota por KO, `+14` por vitória no timer, `-26` por derrota no timer e `-10` para ambos em caso de empate.

---

## 5. Estrutura do Projeto

```text
KingOf-fAIgthers/
├── agents/
│   ├── q_agent.py          # Agente tabular, epsilon-greedy e agente aleatório
│   └── training.py         # Treinamento self-play e avaliações periódicas
├── environment/
│   ├── config.py           # Configuração de combate e hiperparâmetros
│   ├── game.py             # Episódios, término e recompensas
│   ├── mechanics.py        # Ataque, parry, dash, stun e projétil
│   └── state.py            # Discretização dos 5184 estados
├── visualization/
│   ├── interface.py        # Modos de Pygame e troca de checkpoints
│   ├── renderer.py         # Renderização da arena e painel Q(s,a)
│   └── statistics.py       # Gráficos de métricas do treinamento
├── models/                 # Tabelas Q finais e checkpoints
├── results/                # Métricas CSV/JSON e gráficos
├── tests/                  # Testes do ambiente, mecânicas e Q-Learning
├── main.py                 # Entrada da aplicação
├── requirements.txt
└── README.md
```

---

## 6. Testes

```bash
pytest -v
```
