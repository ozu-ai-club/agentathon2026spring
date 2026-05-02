# Snake Arena — ÖZÜ AI Agentathon

50x50 toroidal bir ızgara üzerinde 1v1 yarışan yapay zeka yılan ajanları. Bu repo hem yarışmanın oyun motorunu/turnuva altyapısını hem de gerçekleştirilen turnuvanın final sonuçlarını içerir.

1v1 AI snake agents competing on a 50×50 toroidal grid. This repository contains both the game engine / tournament framework used for the competition and the final results of the tournament that was held.

![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
![Pygame](https://img.shields.io/badge/pygame-2.5+-green)
![NumPy](https://img.shields.io/badge/numpy-1.24+-orange)

---

## Yarışma / The Competition

**ÖZÜ AI Agentathon** — 9 takım, her biri kendi `SnakeAgent` uygulamasını gönderdi. Her takım çifti round-robin formatında **eşleşme başına 100 oyun** oynadı (toplam 36 eşleşme, 3,600 oyun). Tüm maçlar `src/league_parallel.py` ile koşuldu.

**ÖZÜ AI Agentathon** — 9 teams each submitted their own `SnakeAgent` implementation. Every pair played **100 games per matchup** in a round-robin format (36 matchups, 3,600 games total). All matches were run with `src/league_parallel.py`.

Görsel sonuç tablosu / Visual leaderboard: [`results/index.html`](results/index.html)
Ham veri / Raw data: [`results/leaderboard.json`](results/leaderboard.json)

---

## Sonuçlar / Final Standings

| Rank | Agent | Points | W | D | L | 🍎 Apples |
|:---:|---|---:|---:|---:|---:|---:|
| 🥇 1 | **MLAgent** | **831.00** | 661 | 19 | 120 | 38,225 |
| 🥈 2 | **pierdoon** | **753.50** | 604 | 33 | 163 | 35,020 |
| 🥉 3 | **tsuchinoko** | **672.50** | 546 | 19 | 235 | 29,860 |
| 4 | void | 551.25 | 447 | 23 | 330 | 30,448 |
| 5 | terminator_agent | 534.50 | 448 | 13 | 339 | 30,313 |
| 6 | edi_agent | 487.50 | 412 | 24 | 364 | 30,167 |
| 7 | makineciler | 283.00 | 239 | 8 | 553 | 16,348 |
| 8 | kurtlarvadisifirat | 133.75 | 112 | 10 | 678 | 22,501 |
| 9 | cansnakesibelcan | 56.25 | 56 | 1 | 743 | 13,746 |

Her ajan 800 oyun oynadı (8 rakip × 100 oyun). Ajan açıklamaları için bkz. [`AGENTS.md`](AGENTS.md).

Each agent played 800 games (8 opponents × 100 games). For per-agent descriptions, see [`AGENTS.md`](AGENTS.md).

---

## Oyun Kuralları / Game Rules

- **Izgara / Grid:** 50×50 toroidal — kenarlar birbirine bağlı / edges wrap around
- **Yılanlar / Snakes:** 2 oyuncu, her biri 3 uzunlukla başlar / 2 players, each starting at length 3
- **Elmalar / Apples:** Izgarada her zaman tam 3 elma; biri yenince yılan 1 büyür / Always exactly 3 on the grid; eating one grows the snake by 1
- **Aksiyonlar / Actions:** `0=UP`, `1=RIGHT`, `2=DOWN`, `3=LEFT`
- **Eşzamanlı hareket / Simultaneous movement:** Her tikte iki yılan aynı anda hareket eder / Both snakes move at the same tick
- **Geri dönüş yok / No reversals:** Yılan 180° kendine dönemez / A snake cannot turn 180° into itself
- **Süre limiti / Time budget:** `get_action` çağrısı **200 ms içinde** dönmelidir; aşılırsa yılan mevcut yönünde devam eder / `get_action` must return within **200 ms**; on timeout the snake continues in its current direction

### Ölüm ve Maç Sonu / Death & Match End

| Koşul / Condition | Sonuç / Result |
|---|---|
| Kafa kendi gövdesine girer / Head into own body | O yılan ölür / That snake dies |
| Kafa rakibin gövdesine girer / Head into opponent's body | O yılan ölür / That snake dies |
| İki kafa aynı hücreye girer / Both heads into the same cell | İkisi de ölür — uzunluktan bağımsız berabere / Both die — draw, regardless of length |
| Bir yılan ölür / One snake dies | Rakip kazanır / Opponent wins |
| 1000 adıma ulaşılır / 1000 steps reached | Daha uzun yılan kazanır; eşitse berabere / Longer snake wins; equal = draw |

### Puanlama / Scoring

Eşleşme başına / Per matchup:
- Galibiyet / Win = **1.00** puan
- Beraberlik / Draw = **0.25** puan
- **Baskınlık bonusu / Dominance bonus:** bir ajan eşleşmedeki oyunların yarısından fazlasını kazanırsa, o eşleşmedeki **her galibiyet 1.25** puan / if an agent wins more than half the games in a matchup, **each win in that matchup counts 1.25**
- Eşitlik bozucu / Tiebreaker: toplam yenen elma / total apples eaten

---

## Kod Tabanı / The Codebase

```
snake-arena/
├── README.md                 # Bu dosya / This file
├── COMPETITION_GUIDE.md      # Tam kullanım rehberi / Full usage guide
├── AGENTS.md                 # Ajan açıklamaları / Per-agent descriptions
├── environment.yml           # Conda ortamı / Conda environment
├── benchmarks/
│   ├── benchmark.py          # Makine hızı / Machine speed benchmark
│   └── benchmark_agents.py   # Ajan başı ms/adım / Per-agent ms/step
├── src/
│   ├── game.py               # Oyun mantığı (render bağımsız) / Pure game logic
│   ├── agent.py              # SnakeAgent temel sınıfı / SnakeAgent base class
│   ├── renderer.py           # Pygame görselleştirici / Pygame visualizer
│   ├── runner.py             # Tek maç CLI'ı / Single-match CLI
│   ├── league.py             # Sıralı turnuva / Sequential round-robin
│   └── league_parallel.py    # Paralel turnuva / Parallel round-robin
├── agents/
│   ├── examples/             # Referans ajanlar / Reference agents (random, greedy)
│   └── submissions/          # 9 takım gönderisi / 9 team submissions
└── results/                  # Final lig çıktıları / Final league outputs
    ├── leaderboard.json      # Ranked sonuçlar / Ranked results
    └── index.html            # Görsel tablo / Visual leaderboard
```

`game.py` motor; `agent.py` takımların uyguladığı sözleşme; `runner.py` / `league.py` / `league_parallel.py` üç giriş noktasıdır.

`game.py` is the engine; `agent.py` is the contract teams implement; `runner.py` / `league.py` / `league_parallel.py` are three entry points (single match, sequential league, parallel league) — all built on the same engine.

---

## Hızlı Başlangıç / Quick Start

```bash
conda env create -f environment.yml
conda activate snake-arena

# Bir maç izle / Watch a match
python -m src.runner --p1 agents/examples/random_agent.py \
                     --p2 agents/examples/greedy_agent.py --gui
```

Tek maç çalıştırma, lig kurma, kıyaslama yapma, ve kendi ajanınızı yazma hakkında ayrıntılar için bkz. [`COMPETITION_GUIDE.md`](COMPETITION_GUIDE.md).

For details on running matches, leagues, benchmarks, and writing your own agent, see [`COMPETITION_GUIDE.md`](COMPETITION_GUIDE.md).

---

## Lisans / License

MIT.
