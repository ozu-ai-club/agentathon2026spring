# Örnek Ajanlar / Example Agents

## random_agent.py
Her adımda rastgele geçerli bir yön seçer. Kendine geri dönmekten kaçınır.

Picks a random valid direction each step. Avoids reversing into itself.

## greedy_agent.py
Toroidal Manhattan mesafesine göre en yakın elmaya doğru hareket eder.

Moves toward the nearest apple using toroidal Manhattan distance.

## Kendi Ajanınızı Yazma / Writing Your Own Agent

1. Bu dosyalardan birini başlangıç noktası olarak kopyalayın / Copy one of these files as a starting point
2. `src.agent`'tan `SnakeAgent` sınıfını miras alın / Subclass `SnakeAgent` from `src.agent`
3. `get_action(observation) -> int` metodunu uygulayın / Implement `get_action(observation) -> int`
4. Aksiyonlar / Actions: `0=UP, 1=RIGHT, 2=DOWN, 3=LEFT`
5. Turnuva için dosyanızı `agents/` klasörüne bırakın / Drop your file into `agents/` for the tournament
