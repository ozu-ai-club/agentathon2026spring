# Agents

All agents inherit from the abstract `SnakeAgent` base class defined in `src/agent.py`.

## Base Class: SnakeAgent

```python
class SnakeAgent:
    def __init__(self, player_id: int) -> None
    def get_action(self, observation: dict) -> int
```

- `__init__` is called once before the match starts with no time limit. Use it for model loading, precomputation, lookup tables, etc.
- `get_action` is called every game step and **must return within 200ms**. If it times out or raises an exception, the snake continues in its current direction.

### Observation Format

```python
{
    "grid": np.ndarray(50, 50),   # 0=empty, 1=my_head, 2=my_body,
                                   # 3=enemy_head, 4=enemy_body, 5=apple
    "step": int,                   # Current game step (0-999)
    "my_head": (x, y),
    "my_length": int,
    "enemy_head": (x, y),
    "enemy_length": int,
    "apples": [(x, y), ...],       # Always 3 apples on the grid
}
```

The grid is always from **your perspective** — you are always `1`/`2`, opponent is always `3`/`4`.

### Return Value

An integer representing the chosen direction: `0=UP`, `1=RIGHT`, `2=DOWN`, `3=LEFT`.

---

## Agent Overview

| Agent | File | Class | Complexity |
|-------|------|-------|------------|
| [Random Agent](#random-agent) | `random_agent.py` | `RandomAgent` | Basic |
| [Greedy Agent](#greedy-agent) | `greedy_agent.py` | `GreedyAgent` | Basic |
| [Terminator Agent](#terminator-agent) | `terminator_agent.py` | `TerminatorAgent` | Intermediate |
| [Void (Ultimate Agent)](#void-ultimate-agent) | `void.py` | `UltimateAgent` | Advanced |
| [CanSnakes (Anti-Greedy)](#cansnakes-anti-greedy) | `cansnakesibelcan.py` | `MyAgent` | Advanced |
| [Edi Agent](#edi-agent) | `edi_agent.py` | `EdiAgent` | Advanced |
| [Tsuchinoko (Deny Agent)](#tsuchinoko-deny-agent) | `tsuchinoko.py` | `DenyAgent` | Advanced |
| [Makineciler (Exploit Agent)](#makineciler-exploit-agent) | `makineciler.py` | `ExploitAgent` | Advanced |
| [Pierdoon (Hybrid Agent)](#pierdoon-hybrid-agent) | `pierdoon.py` | `GreedyAgent` | Advanced |
| [ML Agent](#ml-agent) | `MLAgent.py` | `MLAgent1` | Advanced |
| [Kurtlar Vadisi Firat](#kurtlar-vadisi-firat) | `kurtlarvadisifirat.py` | `MyAgentB` | Intermediate |

---

## Random Agent

**File:** `random_agent.py` | **Class:** `RandomAgent`

The simplest baseline agent. Picks a random valid direction each step while avoiding reversals and its own body. Useful as a lower-bound benchmark.

**Mechanics:**
- Filters out reverse direction and own body cells
- Selects uniformly at random from remaining valid moves
- Falls back to going straight if all moves lead to body

---

## Greedy Agent

**File:** `greedy_agent.py` | **Class:** `GreedyAgent`

A simple baseline that always chases the nearest apple. Makes no attempt to avoid the opponent or manage space.

**Mechanics:**
- Finds the nearest apple by toroidal Manhattan distance
- Evaluates each non-reverse direction and picks the one that minimizes distance to that apple
- Avoids own body but ignores enemy position entirely

---

## Terminator Agent

**File:** `terminator_agent.py` | **Class:** `TerminatorAgent`

An intermediate-level agent that balances apple pursuit with spatial awareness using flood fill.

**Mechanics:**
- Filters valid moves (empty, apple, or enemy head cells)
- Computes flood fill reachable area for each candidate move (capped at `body_length + 75`)
- Tracks enemy's possible next positions for risk assessment
- Scores moves using a tuple-based priority system:
  1. Avoid moving directly onto the enemy head
  2. Maximize capped reachable space (survival)
  3. Avoid cells adjacent to enemy's next moves
  4. Maximize total reachable space
  5. Minimize distance to nearest apple

---

## Void (Ultimate Agent)

**File:** `void.py` | **Class:** `UltimateAgent`

A high-level agent combining A* pathfinding, flood fill, and adversarial heuristics.

**Strategy Stack:**
1. **Safety Filter** — eliminates immediately lethal moves
2. **Flood Fill** — evaluates reachable area for each candidate (survival check)
3. **A\* Pathfinding** — finds heuristic-guided optimal path to nearest apple using toroidal Manhattan distance as an admissible heuristic
4. **Adversarial Pressure** — when longer than enemy, actively tries to compress opponent's space; simulates how each move affects the enemy's flood fill area and A* apple path
5. **Lookahead** — predicts enemy's next possible positions to avoid head-on collisions
6. **Fallback** — if all moves are dangerous, picks the one with maximum flood fill

**Key Decisions:**
- When **longer** than enemy: aggressively cuts off opponent's apple paths and compresses their area, with a +150 bonus for completely blocking their A* route
- When **shorter**: focuses purely on growth by prioritizing apple distance and own flood fill
- **Last 100 steps**: if ahead in length, applies bonus to maintain the lead
- Head-on risk applies a -500 penalty; tight spaces (<10 cells) get escalating penalties

---

## CanSnakes (Anti-Greedy)

**File:** `cansnakesibelcan.py` | **Class:** `MyAgent`

A sophisticated adaptive agent designed specifically to counter greedy-style opponents. Features opponent behavior detection with hysteresis and multiple operating modes.

**Opponent Detection:**
- Infers enemy direction from neck position each tick
- Tracks directional stability over last 6 moves to classify opponent style:
  - **greedy_like** — stable, predictable direction changes (confidence >= +3)
  - **random_like** — erratic movement (confidence <= -3)
  - **neutral** — inconclusive
- Uses confidence hysteresis (-6 to +6) to prevent mode flipping
- Monitors enemy's apple commitment rate (how often they move closer to their nearest apple)

**Operating Modes:**
- **Tempo** (vs greedy): aggressive apple contesting, allows controlled adjacency, high apple aggression (1.8x), punishes greedy flows
- **Stability** (vs random): defensive, avoids risk, prefers space, wider adjacency avoidance radius, reduced apple priority
- **Closure** (winning): protects lead, heavily penalizes tunnels/corridors, minimizes apple pursuit, maximizes mobility

**Key Mechanics:**
- Predicts greedy enemy's next move by simulating their apple-chasing logic
- Early-game opening (steps 4-80): contests apples the opponent is committed to, with apple denial priority
- Corridor/tunnel detection: walks single-exit chains up to depth 6 to avoid dead ends
- Dominance override: when a move has safe space, good mobility, and leaves opponent cramped, takes it immediately
- Small nondeterminism (15% chance) among near-equal top moves to avoid predictability

---

## Edi Agent

**File:** `edi_agent.py` | **Class:** `EdiAgent`

A weight-driven heuristic agent whose scoring parameters can be tuned via evolutionary optimization. Uses numpy boolean arrays for optimized flood fill performance.

**Weight System:**
- 17 configurable weights controlling area scoring, apple attraction, enemy penalties, and phase bonuses
- Loads weights from `edi_weights.npy` if present; otherwise uses hardcoded defaults
- Designed to be trained externally with `train_edi.py` (evolutionary parameter search)

**Scoring Components:**
- **Area traps**: escalating penalties for flood fill areas below thresholds (5, 10, half-length, full-length)
- **Apple attraction**: phase-dependent weights — aggressive early (18x), reduced when ahead late (4x), boosted when behind (16x); +600 bonus for immediate apple pickup
- **Enemy head danger**: heavily penalized when behind (-9000), moderate when ahead (-3000), intermediate when equal (-6000)
- **Enemy reach**: distinguishes dangerous reach (-2500 when enemy is longer) from safe reach (-400)
- **Phase bonuses**: late-game ahead bonus (+150) for safe play; behind bonus (+80) for urgency; slight center attraction (0.2x)

**Performance Optimizations:**
- Uses persistent numpy boolean array for flood fill (avoids set allocation each step)
- Early exit from flood fill when area exceeds `2 * body_length + 20`
- Blocked cells extracted directly via numpy `where`

---

## Tsuchinoko (Deny Agent)

**File:** `tsuchinoko.py` | **Class:** `DenyAgent`

A denial-focused agent whose core strategy is to steal the opponent's best apple rather than pursue its own.

**Priority Stack (hard, not weighted):**
1. **Trap Check (P0)** — every candidate must pass flood fill >= `body_length * 1.15`; hard gate, no exceptions
2. **A\* Distance (P1)** — computes A* distance for both snakes to all 3 apples, with a cost penalty for cells adjacent to enemy head
3. **Identify Target (P2)** — determines which apple the opponent would naturally go for (their closest by A*)
4. **Steal (P3)** — if we can reach the enemy's best apple before them (or within +1 step), steal it
5. **Own Apple (P4)** — otherwise take the apple we're closest to
6. **Re-evaluate (P5)** — recalculates every tick as positions change

**Key Insight:** Denying the opponent's best apple simultaneously starves them AND feeds us, making it more valuable than taking our own closest apple.

**Fallback:** When no apple path passes the trap check, switches to space-maximization with apple distance as tiebreaker, penalizing enemy proximity and cells in enemy's reach.

---

## Makineciler (Exploit Agent)

**File:** `makineciler.py` | **Class:** `ExploitAgent`

A state-machine agent with aggressive pursuit and multi-step lookahead safety checks.

**States:**
| State | Trigger | Behavior |
|-------|---------|----------|
| **HUNT** | Default / lost lead | Chase apples, contest when closer, moderate enemy tracking |
| **PRESS** | Length advantage >= 1 | Close distance to enemy, reduce their mobility |
| **KILL** | Length advantage >= 2, enemy within 7 cells | Maximize enemy mobility reduction, heavy close-range bonus |
| **FLEE** | Enemy too far while pressing | Move to center, maximize distance from enemy |
| **SURVIVE** | Average flood fill < 3x body length | Chase own tail and enemy tail for space |

**Safety System (Multi-Step):**
- **Immediate collision**: checks own body, enemy body, enemy head, and head-to-head risk (allows aggressive H2H only with kill margin >= 2)
- **Snake reconstruction**: rebuilds ordered snake body from grid for accurate tail-pass simulation
- **Tail-pass awareness**: own tail is passable; enemy tail is passable only if enemy won't grow and isn't too close
- **2-step exit check**: simulates the move, then verifies at least one valid second step exists
- **3-step exit check**: for low-flood situations, verifies a 3-deep safe chain exists
- **Enemy mobility estimation**: after simulating our move, counts opponent's remaining legal moves

**Finisher Override:** When kill margin is met, re-evaluates all safe directions with a combined flood + enemy mobility score to pick the most lethal move.

---

## Pierdoon (Hybrid Agent)

**File:** `pierdoon.py` | **Class:** `GreedyAgent`

A computationally intensive agent combining iterative deepening minimax with alpha-beta pruning, Voronoi territory analysis, BFS path caching, and parallel lock detection.

**Core Systems:**
- **Iterative Deepening Minimax**: searches up to depth 9 with alpha-beta pruning, with a 150ms time budget (out of 200ms limit); each depth improves the previous best
- **Voronoi Territory**: simultaneous BFS from both heads to partition the grid; cells with fewer free neighbors (tunnels) are devalued to 0.3x
- **BFS Path Caching**: caches computed paths and BFS distances per turn; reuses path if the target apple hasn't changed
- **Parallel Lock Detection**: if both snakes move in the same direction for 3+ consecutive turns while adjacent, breaks the pattern by deprioritizing aggression and heavily boosting apple pursuit

**Dynamic Weight System:**
- Adjusts apple, territory, aggression, interception, and minimax weights based on:
  - Game phase (early: apple-heavy; late + behind: desperate apple mode)
  - Length ratio (behind: 2x apple, 0.7x territory)
  - Large deficit (>= 7): enables kamikaze head-on collision for potential draws

**Apple Selection:** Uses BFS distances to filter apples — abandons apples the enemy will reach first (unless behind in length, then takes the risk). Evaluates danger level of apple surroundings and territory expansion potential.

---

## ML Agent

**File:** `MLAgent.py` | **Class:** `MLAgent1`

A heuristic agent with detailed BFS-based evaluation, apple classification, and optional JSONL logging for analysis.

**Apple Classification:**
- **Claimable**: our BFS distance < enemy's (safe to pursue)
- **Contested**: equal BFS distance (risky but may be worth it)
- **Lost**: enemy is closer (skip unless behind in length or late game)
- Target selection adapts: when behind or past step 700, includes contested apples

**Operating Modes:**
| Mode | Trigger | Focus |
|------|---------|-------|
| **Collect** | Default | Minimize distance to target apples (1700x weight), moderate space bonus |
| **Pressure** | Length +2, enemy within 6, less space | Close distance to enemy (160x), reduce enemy space (35-80x) |
| **Kill** | Length +3, enemy within 5, enemy cramped | Maximum enemy compression (220x distance, 90-180x space), massive bonus for trapping (18000+) |

**Key Mechanics:**
- Precomputes full neighbor lookup table at `__init__` for all 2500 grid cells (zero per-step allocation)
- Simulates every combination of own move + enemy move to compute worst-case and best-case enemy space
- Enemy contact risk: penalized in kill mode when ahead (avoid draws), rewarded when behind (force draws)
- Momentum bonus (+40) for continuing in the same direction
- Late game (step >= 700): if ahead, bonus for space control; if behind, extra apple urgency

**Logging:** Can output per-step JSONL logs with full decision breakdown (mode, scores, distances, apple classification). Disabled by default for tournament speed.

---

## Kurtlar Vadisi Firat

**File:** `kurtlarvadisifirat.py` | **Class:** `MyAgentB`

A mode-based agent with clear strategic switching between growth, aggression, and survival.

**Strategic Modes:**
| Mode | Condition | Behavior |
|------|-----------|----------|
| **GELISIM** (Growth) | Default | Chase nearest apple (50x distance penalty), follow own tail for safety (5x) |
| **AGRESIF** (Aggressive) | Length > enemy + 2, distance < 12 | Close in on enemy (150x proximity reward), apples secondary (10x) |
| **BARISCIL** (Peaceful) | Length <= enemy, distance < 10 | Flee from enemy (100x distance reward), seek own tail as safe zone (60x) |

**Safety Mechanics:**
- Flood fill for each candidate move (limit 250 cells); -500,000 penalty if area < body length + 2
- Head-on protection: -200,000 penalty for entering enemy's adjacent cells when not longer
- Tunnel detection: counts obstacles around target cell; penalizes cells with 2+ surrounding walls/bodies (-10,000 per obstacle)
- Tail-finding: locates own tail via `np.argwhere` as a safe retreat point
