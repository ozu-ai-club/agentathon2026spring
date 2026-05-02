# Ajanlar / Agents

Bu klasör iki alt dizine bölünmüştür / This folder is split into two subdirectories:

- `examples/` — referans ajanlar (başlangıç noktası) / reference agents (starting points)
- `submissions/` — takım gönderileri / team submissions

Lig çalıştırıcıları her iki alt dizini özyinelemeli olarak tarar.
The league runners scan both subdirectories recursively.

## examples/random_agent.py
Her adımda rastgele geçerli bir yön seçer. Kendine geri dönmekten kaçınır.

Picks a random valid direction each step. Avoids reversing into itself.

## examples/greedy_agent.py
Toroidal Manhattan mesafesine göre en yakın elmaya doğru hareket eder.

Moves toward the nearest apple using toroidal Manhattan distance.

## Kendi Ajanınızı Yazma / Writing Your Own Agent

1. `examples/` içindeki dosyalardan birini başlangıç noktası olarak kopyalayın / Copy one of the files in `examples/` as a starting point
2. `src.agent`'tan `SnakeAgent` sınıfını miras alın / Subclass `SnakeAgent` from `src.agent`
3. `get_action(observation) -> int` metodunu uygulayın / Implement `get_action(observation) -> int`
4. Aksiyonlar / Actions: `0=UP, 1=RIGHT, 2=DOWN, 3=LEFT`
5. Turnuva için dosyanızı `agents/submissions/` klasörüne bırakın / Drop your file into `agents/submissions/` for the tournament
