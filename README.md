# Fighting Q-Learning — Ambiente de Aprendizado por Reforço Multiagente

Demonstração interativa e didática de **Aprendizado por Reforço Tabular (Q-Learning)** aplicada a um jogo de luta 2D por turnos simultâneos e soma zero (*zero-sum*). Dois agentes independentes aprendem estratégias de combate do zero por tentativa e erro (*Independent Q-Learning* em *self-play*), sem redes neurais e sem regras fixas de decisão.

---

## 1. Requisitos e Instalação

- **Python 3.11+**
- Dependências listadas em `requirements.txt` (`numpy`, `pygame`, `matplotlib`, `pandas`, `pytest`).

No diretório do projeto (`KingOf-fAIgthers/`):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 2. Modos de Execução

Todos os modos são executados a partir de `main.py`:

### Modo 1 — Treinamento (Headless, sem Pygame)

Executa o treinamento multiagente em alta velocidade sem abrir janela gráfica, realiza avaliações periódicas com $\epsilon = 0$ (sem atualizar as tabelas Q), salva as tabelas treinadas em `models/*.npy`, exporta métricas reais em `results/*.csv` e gera os gráficos em `results/*.png`:

```bash
python main.py --mode train --episodes 30000 --seed 42
```

Parâmetros opcionais de experimentação:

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

### Modo 2 — Demonstração (Agente Treinado vs Agente Aleatório no Pygame)

Carrega a tabela Q treinada e executa uma luta no Pygame com **$\epsilon = 0$** contra um **Agente Aleatório** ($p = 20\%$ por ação), permitindo comparar claramente o comportamento entre as épocas `1` a `5` sem espelhamento entre dois agentes idênticos:

```bash
python main.py --mode demo
# Ou iniciar diretamente em uma época específica salva (ex.: 0, 10, 30, 100, 300, 1000, 30000):
python main.py --mode demo --epoch 100
```

### Modo 3 — Self-Play (Agente A vs Agente B no Pygame)

Permite visualizar os dois agentes treinados lutando entre si com $\epsilon = 0$ (também acessível apertando `M` durante a demonstração):

```bash
python main.py --mode selfplay
```

### Controles Interativos na Janela Pygame

| Tecla | Função |
|---|---|
| `1` a `7` (ou `E`) | **Troca ao vivo entre as épocas salvas** (`0`, `10`, `30`, `100`, `300`, `1.000` e `30.000` ep.) |
| `H` | Ativa / desativa a visualização das **Hitboxes e Hurtboxes** |
| `ESPAÇO` | Pausa / continua a luta (ideal para explicar uma decisão ao vivo) |
| `N` ou `→` | Avança 1 etapa visual (`[1/2 Decisão]` $\rightarrow$ `[2/2 Ação]`) |
| `M` | Alterna ao vivo entre **Demonstração (vs Aleatório)** e **Self-Play (A vs B)** |
| `R` | Reinicia a partida atual |
| `↑` / `↓` | Aumenta / reduz a velocidade entre turnos |
| `ESC` ou `Q` | Fecha a janela |

---

## 3. Mecânicas de Combate e Simultaneidade

### Ações Disponíveis e Cooldown Individual (5 ações)

| Índice | Ação | Recarga | Comportamento |
|---:|---|---:|---|
| `0` | **Neutro** | `0` turnos | Ação base sem movimento ou ataque (fallback quando em stun ou recarga). |
| `1` | **Ataque** | `0` turnos | Golpe corpo a corpo sem recarga (`10 HP` de dano quando sua hitbox toca a hurtbox adversária). |
| `2` | **Parry** | `2` turnos | Anula `Ataque` em alcance aplicando **Stun por 2 turnos** ao atacante; reflete `Projétil` causando `8 HP` ao emissor. |
| `3` | **Dash** | `1` turno | Reduz a distância em até `2` unidades (sem ultrapassar o oponente) e esquiva de `Projétil`. |
| `4` | **Projétil** | `2` turnos | Disparo físico com hitbox própria que viaja pela arena **sem limite de alcance** (`8 HP` de dano ao colidir com a hurtbox). |

### Ordem Determinística de Resolução Simultânea e Timer Anti-Stalling

Ambos os agentes escolhem suas ações simultaneamente com base no estado anterior ao turno. Cada partida possui um **timer regressivo de `60` turnos** que encerra a luta penalizando passividade (*stalling*). Cada turno é resolvido em 4 etapas simétricas:

1. **Pré-validação (Stun e Recarga por Ação)**: lutadores com `stun > 0` têm sua ação convertida em `Neutro`. Tentativas de executar qualquer ação ativa cujo cooldown esteja `> 0` convertem-se em `Neutro` e recebem penalidade (`-1.0`).
2. **Defesas e Ataques**: resolvidos simultaneamente usando a distância prévia ao movimento (`PARRY!`, `REFLECT!`, `DODGE!`, `STUN!`, `HIT!`). Projéteis refletidos retornam imediatamente e não podem ser refletidos novamente no mesmo turno.
3. **Movimentação (`Dash`)**: aproximação simétrica respeitando a distância mínima de `1` unidade.
4. **Timer, Anti-Stalling e Desempate por Vida**:
   - **Stalling em partida**: `4` ou mais turnos consecutivos sem dano e sem redução de distância ativam `STALLING!` (`-2.0` para ambos os agentes por turno passivo).
   - **Fim do Timer (`TIME OVER!`)**: o critério de desempate é a **vida restante (o maior HP vence)**, aplicando penalidade de *timeout stalling* (`-6.0`) em relação ao KO direto para incentivar finalizações rápidas.
   - **Empate (`HP igual` no fim do timer ou KO duplo simultâneo)**: **ambos os agentes perdem `10` pontos (`-10.0` cada)**.

---

## 4. Modelagem de Aprendizado por Reforço

### Espaço de Estados Discreto (`5.184` estados)

Cada agente observa o ambiente sob sua **própria perspectiva** (invertendo atributos próprios e adversários de forma consistente):

- **Distância** (`3`): `Próxima` ($\le 1$), `Média` ($2..5$), `Distante` ($\ge 6$)
- **Vida própria e adversária** (`3 × 3`): `Baixa`, `Média`, `Alta`
- **Stun próprio e adversário** (`2 × 2`)
- **Recargas próprias de habilidades** (`2^3 = 8`): `Parry`, `Dash`, `Projétil`
- **Recarga de Parry adversária** (`2`)
- **Percepção visual de projéteis chegando** (`3`): `Nenhum`, `Longe` (em voo, fora de alcance imediato) e `Perto!` (prestes a colidir com a hurtbox/parrybox neste turno, permitindo reagir com `Parry` ou `Dash`)

$$\text{Total de estados} = 3 \times 3 \times 3 \times 2 \times 2 \times 8 \times 2 \times 3 = 5.184 \implies Q \in \mathbb{R}^{5184 \times 5}$$

### Atualização Q-Learning e Recompensas

Após cada turno, cada agente atualiza sua própria tabela Q de forma independente:

$$Q(s,a) \leftarrow Q(s,a) + \alpha \left[ r + \gamma \max_{a'} Q(s',a') - Q(s,a) \right]$$

As recompensas combinam troca simétrica de dano com penalidades anti-stalling e desempate por vida:

$$R_i = (\text{Dano causado} - \text{Dano recebido}) + R_{\text{terminal}, i} - P_{\text{recarga}, i} - P_{\text{stalling}}$$

com $R_{\text{terminal}} = +20$ para vitória por KO (`+14` por maior vida ao fim do timer), $-20$ para derrota por KO (`-26` ao fim do timer) e **$-10$ para ambos em caso de empate**.

---

## 5. Estrutura do Projeto

```text
KingOf-fAIgthers/
├── agents/
│   ├── q_agent.py          # Tabela Q (432x5) em NumPy, epsilon-greedy e RandomAgent
│   └── training.py         # Treinamento self-play headless e avaliações periódicas (ε=0)
├── environment/
│   ├── config.py           # Parâmetros centralizados de combate e hiperparâmetros Q
│   ├── game.py             # Controle de episódios, término e recompensas zero-sum
│   ├── mechanics.py        # Resolução simultânea de ataque, parry, dash, stun e projétil
│   └── state.py            # Discretização bijetiva dos 432 estados por perspectiva
├── visualization/
│   ├── interface.py        # Controle interativo dos modos Demonstração e Comparação
│   ├── renderer.py         # Arena 2D Pygame, Painel de Informações e Painel Q(s,a)
│   └── statistics.py       # Gráficos Matplotlib com médias móveis de dados reais
├── models/                 # Tabelas Q treinadas (.npy) e resumo do treinamento (.json)
├── results/                # Métricas (.csv/.json) e gráficos gerados (.png)
├── tests/                  # Testes automatizados (mecânicas, ambiente e Q-Learning)
├── main.py                 # CLI principal (--mode train | demo | compare)
├── requirements.txt
└── README.md
```

---

## 6. Testes Automatizados

Execute toda a suíte de testes com `pytest`:

```bash
pytest -v
```

---

## 7. Roteiro Sugerido para Apresentação (5 Minutos)

1. **Conceito e Modelagem (1 min)**: mostre no `README.md` / `environment/state.py` como a luta é reduzida a `432` estados discretos e `5` ações com recompensas de soma zero ($R_B = -R_A$).
2. **Treinamento e Gráficos Reais (1,5 min)**: abra `results/training_dashboard.png` (ou `win_rates.png`, `rewards_per_episode.png` e `epsilon_decay.png`) para mostrar o decaimento do $\epsilon$ e o salto na taxa de vitória nas avaliações periódicas ($\epsilon = 0$).
3. **Modo Comparação ao Vivo (1,5 min)**: execute `python main.py --mode compare`, pressione `ESPAÇO` e avance turno a turno com `N`. Mostre no **Painel de Aprendizado** as barras `Q(s, a)` em tempo real: o agente aproxima-se com `Dash`, bloqueia/reflete com `Parry` e pune imediatamente o `Stun` com `Ataque`.
4. **Modo Demonstração Self-Play (1 min)**: pressione `M` na própria janela Pygame para alternar ao **Modo 2 (Agente A vs Agente B)** e demonstrar o equilíbrio defensivo aprendido quando dois agentes treinados se enfrentam sem exploração ($\epsilon = 0$).
