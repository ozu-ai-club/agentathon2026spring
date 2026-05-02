"""
Ultimate Snake Agent — A* + Flood-fill + Adversarial Heuristics
================================================================
Mevcut BFS tabanlı agent'ın geliştirilmiş versiyonu.

Temel fark:
- BFS elma hedefleme → A* ile hedefli, sezgisel (heuristic) yol bulma
- A* toroidal Manhattan mesafesini heuristic olarak kullanır
- Daha az node expand eder → daha hızlı, daha akıllı

Strategy stack:
1. SAFETY FILTER   — anlık ölüm hamlelerini eler
2. FLOOD FILL      — her aday hamle için ulaşılabilir alan (hayatta kalma)
3. A* PATH         — en yakın elmaya heuristic-guided optimal yol
4. ADVERSARIAL     — uzunsa rakibi sıkıştır, kısaysa büyü
5. LOOKAHEAD       — rakibin bir sonraki hamlesini simüle et
6. FALLBACK        — tüm hamleler tehlikeliyse en büyük flood-fill seç

Sadece stdlib + numpy. Turnuva makinesinde çalışır.
"""

from __future__ import annotations

import heapq
import numpy as np
from collections import deque
from src.agent import SnakeAgent

# ── sabitler ─────────────────────────────────────────────────────────────────
UP, RIGHT, DOWN, LEFT = 0, 1, 2, 3
GRID = 50
_DVX = {UP: 0,  RIGHT: 1, DOWN: 0,  LEFT: -1}
_DVY = {UP: -1, RIGHT: 0, DOWN: 1,  LEFT:  0}
OPPOSITES  = {UP: DOWN, DOWN: UP, LEFT: RIGHT, RIGHT: LEFT}
ALL_ACTIONS = [UP, RIGHT, DOWN, LEFT]

MY_HEAD = 1
MY_BODY = 2
EN_HEAD = 3
EN_BODY = 4
APPLE   = 5
EMPTY   = 0


# ── yardımcı fonksiyonlar ────────────────────────────────────────────────────

def _next(x: int, y: int, action: int):
    return (x + _DVX[action]) % GRID, (y + _DVY[action]) % GRID


def _build_obstacles(grid: np.ndarray) -> set:
    ys, xs = np.where((grid == MY_BODY) | (grid == EN_HEAD) | (grid == EN_BODY))
    return set(zip(xs.tolist(), ys.tolist()))


def _toroidal_dist(ax, ay, bx, by) -> int:
    """Toroidal Manhattan mesafesi — A* heuristic olarak kullanılır."""
    dx = min(abs(ax - bx), GRID - abs(ax - bx))
    dy = min(abs(ay - by), GRID - abs(ay - by))
    return dx + dy


# ── A* yol bulma ─────────────────────────────────────────────────────────────

def astar(start_x: int, start_y: int,
          targets: set,
          obstacles: set) -> tuple[int, int | None]:
    """
    A* ile toroidal grid üzerinde en kısa yolu bulur.

    BFS'den farkı: her adımda hedefe en yakın node'u önce expand eder.
    Heuristic: toroidal Manhattan mesafesi (admissible, consistent).

    Returns: (mesafe, ilk_hamle) veya (inf, None) ulaşılamıyorsa.
    """
    if not targets:
        return (10**9, None)

    # Hedefe en yakın toroidal mesafe (multi-target heuristic)
    def h(x, y):
        return min(_toroidal_dist(x, y, tx, ty) for tx, ty in targets)

    # heap: (f_score, g_score, x, y, first_action)
    start_h = h(start_x, start_y)
    heap = []

    for a in ALL_ACTIONS:
        nx, ny = _next(start_x, start_y, a)
        if (nx, ny) not in obstacles:
            g = 1
            f = g + h(nx, ny)
            heapq.heappush(heap, (f, g, nx, ny, a))

    visited = {(start_x, start_y)}

    while heap:
        f, g, cx, cy, first_a = heapq.heappop(heap)

        if (cx, cy) in visited:
            continue
        visited.add((cx, cy))

        if (cx, cy) in targets:
            return (g, first_a)

        for a in ALL_ACTIONS:
            nx, ny = _next(cx, cy, a)
            if (nx, ny) not in visited and (nx, ny) not in obstacles:
                new_g = g + 1
                new_f = new_g + h(nx, ny)
                heapq.heappush(heap, (new_f, new_g, nx, ny, first_a))

    return (10**9, None)


# ── flood fill ────────────────────────────────────────────────────────────────

def flood_fill(start_x: int, start_y: int,
               obstacles: set, limit: int = 500) -> int:
    """BFS flood fill — ulaşılabilir hücre sayısını döner."""
    if (start_x, start_y) in obstacles:
        return 0
    visited = {(start_x, start_y)}
    queue   = deque([(start_x, start_y)])
    count   = 0
    while queue and count < limit:
        cx, cy = queue.popleft()
        count += 1
        for a in ALL_ACTIONS:
            nx, ny = _next(cx, cy, a)
            if (nx, ny) not in visited and (nx, ny) not in obstacles:
                visited.add((nx, ny))
                queue.append((nx, ny))
    return count


# ── rakip hamle tahmini (1 adım lookahead) ───────────────────────────────────

def _enemy_next_positions(ex: int, ey: int,
                           obstacles: set) -> set:
    """
    Rakibin bir sonraki adımda gidebileceği tüm pozisyonları döner.
    Head-on tuzak kurmak veya kaçınmak için kullanılır.
    """
    positions = set()
    for a in ALL_ACTIONS:
        nx, ny = _next(ex, ey, a)
        if (nx, ny) not in obstacles:
            positions.add((nx, ny))
    return positions


# ── ana agent ─────────────────────────────────────────────────────────────────

class UltimateAgent(SnakeAgent):
    """
    A* tabanlı adversarial snake agent.
    Flood-fill hayatta kalma + A* elma hedefleme + bölge kontrolü.
    """

    def __init__(self, player_id: int) -> None:
        super().__init__(player_id)
        self.last_direction = RIGHT if player_id == 1 else LEFT

    def get_action(self, observation: dict) -> int:
        grid   = observation["grid"]
        my_head = observation["my_head"]
        my_len  = observation["my_length"]
        en_head = observation["enemy_head"]
        en_len  = observation["enemy_length"]
        apples  = observation["apples"]
        step    = observation["step"]

        hx, hy = my_head
        ex, ey = en_head

        # ── 1. engel seti ─────────────────────────────────────────────────
        obstacles = _build_obstacles(grid)

        # ── 2. aday hamleleri bul ─────────────────────────────────────────
        opposite  = OPPOSITES[self.last_direction]
        safe      = []
        danger    = []

        # Rakibin bir adım sonra gidebileceği pozisyonlar
        enemy_next = _enemy_next_positions(ex, ey, obstacles)

        for a in ALL_ACTIONS:
            if a == opposite:
                continue
            nx, ny = _next(hx, hy, a)
            cell = grid[ny, nx]

            # Anlık ölüm
            if cell in (MY_BODY, EN_BODY):
                continue

            # Head-on riski
            if (nx, ny) in enemy_next:
                danger.append((a, nx, ny))
            else:
                safe.append((a, nx, ny))

        candidates = safe if safe else danger
        if not candidates:
            return self.last_direction

        # ── 3. flood fill — her aday için ────────────────────────────────
        fill_counts = {}
        for a, nx, ny in candidates:
            fill_counts[a] = flood_fill(nx, ny, obstacles)

        # ── 4. A* ile elma hedefleme ──────────────────────────────────────
        apple_set = set(apples)
        apple_dist, apple_action = astar(hx, hy, apple_set, obstacles)

        # ── 5. düşman bölge fill (agresyon için) ─────────────────────────
        en_fill_base = flood_fill(ex, ey, obstacles, limit=300)

        # ── 6. puanlama ───────────────────────────────────────────────────
        best_action = candidates[0][0]
        best_score  = -10**9

        for a, nx, ny in candidates:
            my_fill = fill_counts[a]

            # Hayatta kalma alanı — en önemli faktör
            score = my_fill * 10.0

            # A* elma çekimi
            if apple_action == a and apple_dist < 10**9:
                # Bu yön doğrudan elmaya gidiyor
                score += max(0, GRID * 2 - apple_dist) * 3.0
            else:
                # Kısmi kredi: bu adım elmaya ne kadar yaklaştırıyor
                if apples:
                    best_apple_dist = min(
                        _toroidal_dist(nx, ny, ax, ay)
                        for ax, ay in apples
                    )
                    score += max(0, GRID - best_apple_dist) * 1.5

            # Agresyon / savunma kararı
            if my_len >= en_len:
                # Uzunuz → rakibi sıkıştır
                new_obs       = obstacles | {(nx, ny)}
                en_fill_after = flood_fill(ex, ey, new_obs, limit=200)
                score += (my_fill - en_fill_after) * 2.0

                # Rakibin önünü kesmek için bonus
                # Bu hamle rakibin A*'ını ne kadar uzatıyor?
                _, enemy_apple_dist_after = astar(ex, ey, apple_set, new_obs)
                if enemy_apple_dist_after == 10**9 and apple_dist < 10**9:
                    score += 150.0  # elma yolunu tamamen kestik!
            else:
                # Kısayız → büyümeye odaklan
                score += my_fill * 2.0

            # Head-on riski cezası
            if (a, nx, ny) in [(d, x, y) for d, x, y in danger]:
                score -= 500.0

            # Dar alan cezası
            if my_fill < 10:
                score -= (10 - my_fill) * 50.0

            # Son 100 adımda uzunluk avantajı daha önemli
            if step > 900 and my_len > en_len:
                score += (my_len - en_len) * 5.0

            if score > best_score:
                best_score  = score
                best_action = a

        self.last_direction = best_action
        return best_action
