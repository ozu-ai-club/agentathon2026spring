# Snake Arena — 1v1 Yapay Zeka Yılan Yarışması / 1v1 AI Snake Competition

Hackathon'lar için geliştirilmiş rekabetçi 1v1 yılan oyunu ortamı. Takımlar, toroidal bir ızgara üzerinde kafa kafaya yarışan yapay zeka ajanları geliştirir. Gerçek zamanlı GUI ile izleme ve lig sistemi ile round-robin turnuvalar düzenlenebilir.

A competitive 1v1 snake game environment built for hackathons. Teams build AI agents that compete head-to-head on a toroidal grid, with a real-time GUI for spectating and a league runner for round-robin tournaments.

![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
![Pygame](https://img.shields.io/badge/pygame-2.5+-green)
![NumPy](https://img.shields.io/badge/numpy-1.24+-orange)

## Hızlı Başlangıç / Quick Start

```bash
# 1. Ortamı oluştur ve aktif et / Create and activate the environment
conda env create -f environment.yml
conda activate snake-arena

# 2. Bir maç izle / Watch a match
python -m src.runner --p1 agents/examples/random_agent.py --p2 agents/examples/greedy_agent.py --gui

# 3. Arayüzsüz çalıştır / Run headless
python -m src.runner --p1 agents/examples/random_agent.py --p2 agents/examples/greedy_agent.py
```

## Oyun Kuralları / Game Rules

- **Izgara / Grid:** 50x50 toroidal (kenarlar birbirine bağlı / edges wrap around)
- **Yılanlar / Snakes:** 2 oyuncu, her biri 3 uzunlukla başlar / 2 players, each starting at length 3
- **Elmalar / Apples:** Izgarada her zaman tam 3 elma bulunur — birini yemek yılanı 1 büyütür / Always exactly 3 on the grid — eating one grows the snake by 1
- **Aksiyonlar / Actions:** `0=UP`, `1=RIGHT`, `2=DOWN`, `3=LEFT`
- **Eşzamanlı hareket / Simultaneous movement:** Her iki yılan her adımda aynı anda hareket eder / Both snakes move at the same time each tick
- **Geri dönüş yok / No reversals:** Yılan 180 derece kendine dönemez / A snake cannot turn 180 degrees into itself

### Ölüm Koşulları / Death Conditions

| Koşul / Condition | Sonuç / Result |
|-----------|--------|
| Kafa kendi gövdesine girer / Head enters own body | O yılan ölür / That snake dies |
| Kafa rakibin gövdesine girer / Head enters opponent's body | O yılan ölür / That snake dies |
| İki kafa aynı hücreye girer / Both heads enter the same cell | İkisi de ölür (berabere), uzunluktan bağımsız / Both die (draw), regardless of length |

### Oyun Sonu / Game End

- Bir yılan ölür → rakip hemen kazanır / A snake dies → opponent wins immediately
- İkisi de ölür → berabere / Both die → draw
- 1000 adıma ulaşılır → uzun yılan kazanır; eşitse berabere / 1000 steps reached → longer snake wins; equal = draw

## Proje Yapısı / Project Structure

```
snake-arena/
├── environment.yml              # Conda ortam tanımı / Conda environment definition
├── benchmarks/
│   ├── benchmark.py             # Makine hızı benchmarkı / Machine speed benchmark
│   └── benchmark_agents.py      # Ajan bazlı hız benchmarkı / Per-agent speed benchmark
├── src/
│   ├── game.py                  # Temel oyun mantığı / Core game logic (no rendering)
│   ├── renderer.py              # Pygame arayüz / Pygame GUI renderer
│   ├── agent.py                 # Temel SnakeAgent sınıfı / Base SnakeAgent class
│   ├── runner.py                # Tekli maç çalıştırıcı / Single match runner
│   ├── league.py                # Sıralı round-robin turnuva / Sequential round-robin tournament
│   └── league_parallel.py       # Paralel round-robin turnuva / Parallel round-robin tournament
├── agents/                      # Ajan uygulamaları / Agent implementations
│   ├── examples/                # Referans ajanlar / Reference agents
│   │   ├── random_agent.py      # Rastgele geçerli hamleler / Random valid moves
│   │   └── greedy_agent.py      # En yakın elmayı kovalayan / Nearest apple chaser
│   └── submissions/             # Takım gönderileri / Team submissions
│       └── ...                  # Tam liste için AGENTS.md'ye bakın / See AGENTS.md for full list
└── results/                     # Lig çıktıları / League output (leaderboard, match logs)
```

## Kullanım / Usage

### Tekli Maç / Single Match

```bash
# Arayüzlü / With GUI
python -m src.runner --p1 agents/examples/random_agent.py --p2 agents/examples/greedy_agent.py --gui

# Seçeneklerle / With options
python -m src.runner --p1 agents/examples/random_agent.py --p2 agents/examples/greedy_agent.py --gui --speed 7 --seed 42

# Arayüzsüz (sadece sonuç yazdırır) / Headless (prints result only)
python -m src.runner --p1 agents/examples/random_agent.py --p2 agents/examples/greedy_agent.py --seed 42
```

| Bayrak / Flag | Açıklama / Description |
|------|-------------|
| `--p1` | Oyuncu 1 ajan dosya yolu / Path to player 1 agent file |
| `--p2` | Oyuncu 2 ajan dosya yolu / Path to player 2 agent file |
| `--gui` | Pygame penceresini aç / Enable pygame window |
| `--speed 1-9` | Oyun hızı (sadece GUI, varsayılan: 5) / Game speed (GUI only, default: 5) |
| `--seed N` | Tekrarlanabilirlik için rastgele tohum / Random seed for reproducibility |

### Lig (Round-Robin Turnuva) / League (Round-Robin Tournament)

#### Sıralı / Sequential

```bash
# Tüm ajanları birbirine karşı çalıştır (varsayılan: eşleşme başına 1000 oyun)
# Run all agents against each other (default: 1000 games per matchup)
python -m src.league --teams-dir agents/ --output results/

# Oyunları canlı izle / Watch games live
python -m src.league --teams-dir agents/ --output results/ --gui
```

#### Paralel / Parallel

```bash
# Daha hızlı turnuvalar için birden fazla worker ile çalıştır
# Run with multiple workers for faster tournaments
python -m src.league_parallel --teams-dir agents/ --output results/ --workers 4
```

Çıktılar: `results/leaderboard.json` ve `results/match_log.json`.
Outputs: `results/leaderboard.json` and `results/match_log.json`.

**Puanlama (eşleşme başına) / Scoring (per matchup):** Her galibiyet = 1.0 puan, her berabere = 0.25 puan. Baskınlık bonusu: bir ajan eşleşmede >500 oyun kazanırsa, her galibiyet = 1.25 puan. Eşitlik bozucu: toplam yenen elma.

Each win = 1.0 pts, each draw = 0.25 pts. Dominance bonus: if an agent wins >500 games in a matchup, each win = 1.25 pts. Tiebreaker: total apples eaten.

### Benchmark

```bash
# Makine hızı benchmarkı — 200ms bütçe payını tahmin eder
# Machine speed benchmark — estimates 200ms budget headroom
python -m benchmarks.benchmark

# Ajan bazlı hız benchmarkı — her ajanın ms/adım değerini ölçer
# Per-agent speed benchmark — measures each agent's ms/step
python -m benchmarks.benchmark_agents
```

## Arayüz Kontrolleri / GUI Controls

| Tuş / Key | Aksiyon / Action |
|-----|--------|
| Space | Duraklat / Devam et — Pause / Resume |
| R | Mevcut maçı yeniden başlat — Restart current match |
| F | Hızlı ileri sar (render atla) — Fast-forward (skip rendering) |
| 1-9 | Hız ayarla / Set speed (1 = 5fps, 5 = 15fps, 9 = 60fps) |
| ESC / Q | Çıkış / Quit |

## Ajan Yazma / Writing an Agent

### 1. `SnakeAgent` Sınıfını Miras Al / Subclass `SnakeAgent`

```python
from src.agent import SnakeAgent

class MyAgent(SnakeAgent):
    def __init__(self, player_id: int) -> None:
        super().__init__(player_id)
        # Model yükle, tablo ön hesapla vb. (süre sınırı yok)
        # Load models, precompute tables, etc. (no time limit)

    def get_action(self, observation: dict) -> int:
        # 200ms içinde dönmeli / Must return within 200ms
        # 0=UP, 1=RIGHT, 2=DOWN, 3=LEFT
        return 1
```

### 2. Gözlem Formatı / Observation Format

```python
{
    "grid": np.ndarray(50, 50),   # 0=boş/empty, 1=benim_kafam/my_head, 2=benim_gövdem/my_body,
                                   # 3=düşman_kafası/enemy_head, 4=düşman_gövdesi/enemy_body, 5=elma/apple
    "step": int,
    "my_head": (x, y),
    "my_length": int,
    "enemy_head": (x, y),
    "enemy_length": int,
    "apples": [(x, y), ...],
}
```

Izgara her zaman **sizin bakış açınızdan** verilir — siz her zaman `1`/`2`, rakip her zaman `3`/`4`'tür.

The grid is always from **your perspective** — you are always `1`/`2`, opponent is always `3`/`4`.

### 3. Ajanınızı Test Edin / Test Your Agent

```bash
python -m src.runner --p1 my_agent.py --p2 agents/examples/greedy_agent.py --gui
```

### 4. Gönder / Submit

`.py` dosyanızı turnuva makinesindeki `agents/submissions/` klasörüne bırakın.

Drop your `.py` file into `agents/submissions/` on the tournament machine.

**Gereksinimler / Requirements:**
- Tek dosya, `SnakeAgent`'ı miras alan tek sınıf / Single file, one class inheriting `SnakeAgent`
- Sadece Python stdlib + numpy (aksi belirtilmedikçe turnuva makinesinde torch/tensorflow yok) / Only Python stdlib + numpy (no torch/tensorflow on tournament machine unless announced)
- `get_action` **200ms** içinde dönmeli (zaman aşımı = düz devam) / `get_action` must return within **200ms** (timeout = continue straight)
- İstisnalar yakalanır ve loglanır (aksiyon mevcut yöne varsayılan olur) / Exceptions are caught and logged (action defaults to current direction)

## Lisans / License

Hackathon kullanımı için geliştirilmiştir. MIT Lisansı.

Built for hackathon use. MIT License.
