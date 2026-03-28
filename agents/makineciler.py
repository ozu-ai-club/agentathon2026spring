from collections import deque
import numpy as np

from src.agent import SnakeAgent
from src.game import UP, RIGHT, DOWN, LEFT, DIRECTION_VECTORS, GRID_SIZE, OPPOSITES

_GS = GRID_SIZE
_DIRS = [UP, RIGHT, DOWN, LEFT]


# ============================================================
# GRID HELPERS (x,y) -> numpy[y,x]
# ============================================================

def gget(arr, pos):
    return arr[pos[1], pos[0]]

def gset(arr, pos, val):
    arr[pos[1], pos[0]] = val


# ============================================================
# BASIC HELPERS
# ============================================================

def toroidal_dist(a, b):
    dx = min(abs(a[0] - b[0]), _GS - abs(a[0] - b[0]))
    dy = min(abs(a[1] - b[1]), _GS - abs(a[1] - b[1]))
    return dx + dy

def next_pos(pos, d):
    dx, dy = DIRECTION_VECTORS[d]
    return ((pos[0] + dx) % _GS, (pos[1] + dy) % _GS)

def neighbors4(pos):
    for d in _DIRS:
        yield d, next_pos(pos, d)

def enemy_may_grow_next(enemy_head, apples):
    a_set = set(apples)
    for d in _DIRS:
        if next_pos(enemy_head, d) in a_set:
            return True
    return False


# ============================================================
# SNAKE RECONSTRUCTION
# ============================================================

def reconstruct_snake(head, body_cells):
    """
    np.where çıktısı sırasız olabileceği için baştan kuyruğa zincir kurar.
    Kopuk kalırsa kalanları sona ekler.
    """
    if not body_cells:
        return [head]

    rem = set(body_cells)
    rem.discard(head)

    snake = [head]
    prev = None
    cur = head

    while rem:
        cands = []
        for _, nb in neighbors4(cur):
            if nb in rem and nb != prev:
                cands.append(nb)

        if not cands:
            snake.extend(list(rem))
            break

        nxt = cands[0]
        snake.append(nxt)
        rem.remove(nxt)
        prev, cur = cur, nxt

    return snake


# ============================================================
# GRID BUILDERS
# ============================================================

def build_grid_strict(my_snake, enemy_snake):
    """
    0=boş, 1=benim body (head hariç), 2=düşman body (head hariç)
    """
    grid = np.zeros((_GS, _GS), dtype=np.int8)
    for s in my_snake[1:]:
        gset(grid, s, 1)
    for s in enemy_snake[1:]:
        gset(grid, s, 2)
    return grid

def build_grid_smart(my_snake, enemy_snake, head, enemy_head, apples):
    """
    Tail-pass:
    - Kendi kuyruğu çoğunlukla geçilebilir
    - Düşman kuyruğu sadece büyüme yoksa ve contest çok yakın değilse geçilebilir
    """
    grid = build_grid_strict(my_snake, enemy_snake)

    if len(my_snake) > 1:
        gset(grid, my_snake[-1], 0)

    if len(enemy_snake) > 1 and not enemy_may_grow_next(enemy_head, apples):
        # biraz daha konservatif
        if toroidal_dist(head, enemy_snake[-1]) > 2:
            gset(grid, enemy_snake[-1], 0)

    return grid


# ============================================================
# FLOOD FILL
# ============================================================

def flood_fill_count(grid, start, blocked):
    if start in blocked or gget(grid, start) != 0:
        return 0

    visited = np.zeros((_GS, _GS), dtype=np.bool_)
    q = deque([start])
    visited[start[1], start[0]] = True
    cnt = 0

    while q:
        x, y = q.popleft()
        cnt += 1
        for d in _DIRS:
            nx, ny = next_pos((x, y), d)
            if not visited[ny, nx] and grid[ny, nx] == 0 and (nx, ny) not in blocked:
                visited[ny, nx] = True
                q.append((nx, ny))
    return cnt


# ============================================================
# AGENT
# ============================================================

class ExploitAgent(SnakeAgent):
    """
    Daha agresif + güvenli sürüm

    State:
      HUNT   -> elma ve contest
      PRESS  -> rakibe baskı
      KILL   -> net üstünlükte bitiriş denemesi
      FLEE   -> riskte mesafe aç
      SURVIVE-> dar alanda hayatta kal
    """

    def __init__(self, player_id: int) -> None:
        super().__init__(player_id)
        self.last_direction = RIGHT if player_id == 1 else LEFT

        self.state = "HUNT"
        self.advantage_threshold = 1
        self.kill_margin = 2       # kafa-kafaya agresif giriş için daha güvenli marj
        self.press_radius = 12
        self.kill_radius = 7

    # ---------------- SAFETY CORE ----------------

    def _enemy_reach_cells(self, enemy_head, enemy_snake, apples):
        cells = set()
        e_body = set(enemy_snake[1:])
        e_tail = enemy_snake[-1] if len(enemy_snake) > 1 else None
        emg = enemy_may_grow_next(enemy_head, apples)

        for d in _DIRS:
            p = next_pos(enemy_head, d)
            if p in e_body and not (p == e_tail and not emg):
                continue
            cells.add(p)
        return cells

    def _is_immediate_collision(
        self,
        p,
        my_snake,
        enemy_snake,
        apples,
        enemy_head,
        my_len,
        enemy_len,
        allow_aggressive_h2h=False,
    ):
        apples_set = set(apples)

        my_body = set(my_snake[1:])
        en_body = set(enemy_snake[1:])

        my_tail = my_snake[-1] if len(my_snake) > 1 else None
        en_tail = enemy_snake[-1] if len(enemy_snake) > 1 else None

        # Kendi gövde
        my_grow = p in apples_set
        if p in my_body and not (p == my_tail and not my_grow):
            return True

        # Düşman gövde
        emg = enemy_may_grow_next(enemy_head, apples)
        if p in en_body and not (p == en_tail and not emg):
            return True

        # Düşman head'in mevcut karesi
        if p == enemy_head:
            return True

        # Head-to-head risk
        enemy_reach = self._enemy_reach_cells(enemy_head, enemy_snake, apples)
        if p in enemy_reach:
            if allow_aggressive_h2h:
                # sadece net üstünlükte izin
                if my_len < enemy_len + self.kill_margin:
                    return True
            else:
                if enemy_len >= my_len - 1:
                    return True

        return False

    def _simulate_my_snake(self, my_snake, new_head, apples):
        if new_head in set(apples):
            return [new_head] + my_snake[:]      # grow
        return [new_head] + my_snake[:-1]        # move

    def _has_second_step_exit(
        self, first_dir, head, my_snake, enemy_snake, apples, enemy_head, my_len, enemy_len, allow_aggressive_h2h
    ):
        p1 = next_pos(head, first_dir)
        sim1 = self._simulate_my_snake(my_snake, p1, apples)
        opp = OPPOSITES.get(first_dir, -1)

        for d2 in _DIRS:
            if d2 == opp and len(sim1) > 1:
                continue
            p2 = next_pos(p1, d2)
            if not self._is_immediate_collision(
                p2, sim1, enemy_snake, apples, enemy_head, len(sim1), enemy_len, allow_aggressive_h2h
            ):
                return True
        return False

    def _has_third_step_exit(
        self, first_dir, head, my_snake, enemy_snake, apples, enemy_head, my_len, enemy_len, allow_aggressive_h2h
    ):
        p1 = next_pos(head, first_dir)
        sim1 = self._simulate_my_snake(my_snake, p1, apples)
        opp1 = OPPOSITES.get(first_dir, -1)

        for d2 in _DIRS:
            if d2 == opp1 and len(sim1) > 1:
                continue
            p2 = next_pos(p1, d2)
            if self._is_immediate_collision(
                p2, sim1, enemy_snake, apples, enemy_head, len(sim1), enemy_len, allow_aggressive_h2h
            ):
                continue

            sim2 = self._simulate_my_snake(sim1, p2, apples)
            opp2 = OPPOSITES.get(d2, -1)

            for d3 in _DIRS:
                if d3 == opp2 and len(sim2) > 1:
                    continue
                p3 = next_pos(p2, d3)
                if not self._is_immediate_collision(
                    p3, sim2, enemy_snake, apples, enemy_head, len(sim2), enemy_len, allow_aggressive_h2h
                ):
                    return True
        return False

    def _enemy_mobility_after_my_move(self, my_next_head, my_snake, enemy_head, enemy_snake, apples):
        sim_my = self._simulate_my_snake(my_snake, my_next_head, apples)
        my_occ = set(sim_my)

        e_body = set(enemy_snake[1:])
        e_tail = enemy_snake[-1] if len(enemy_snake) > 1 else None
        emg = enemy_may_grow_next(enemy_head, apples)

        legal = 0
        for d in _DIRS:
            p = next_pos(enemy_head, d)
            if p in my_occ:
                continue
            if p in e_body and not (p == e_tail and not emg):
                continue
            legal += 1
        return legal

    # ---------------- STATE UPDATE ----------------

    def _update_state(self, length_diff, enemy_dist):
        if self.state == "HUNT":
            if length_diff >= self.advantage_threshold:
                self.state = "PRESS"

        elif self.state == "PRESS":
            if length_diff <= 0:
                self.state = "HUNT"
            elif length_diff >= 2 and enemy_dist <= self.kill_radius:
                self.state = "KILL"
            elif enemy_dist > self.press_radius + 4:
                self.state = "FLEE"

        elif self.state == "KILL":
            if length_diff <= 0:
                self.state = "HUNT"
            elif enemy_dist > self.kill_radius + 3:
                self.state = "PRESS"

        elif self.state == "FLEE":
            if length_diff <= 0:
                self.state = "HUNT"
            elif enemy_dist <= self.press_radius:
                self.state = "PRESS"

    # ---------------- SCORES ----------------

    def _score_hunt(self, p, apples, enemy_head, flood, my_snake, enemy_snake):
        score = 0.0

        if apples:
            nearest = min(apples, key=lambda a: toroidal_dist(p, a))
            my_d = toroidal_dist(p, nearest)
            en_d = toroidal_dist(enemy_head, nearest)

            score -= my_d * 4.0  # agresif apple pursuit
            if my_d <= en_d:
                score += 8.0      # contested steal
            elif my_d == en_d + 1:
                score += 3.0

        score += flood * 0.9      # güvenlik
        score -= toroidal_dist(p, enemy_head) * 0.45  # çok kaçma

        en_mob = self._enemy_mobility_after_my_move(p, my_snake, enemy_head, enemy_snake, apples)
        score += (4 - en_mob) * 2.8

        return score

    def _score_press(self, p, enemy_head, flood, my_snake, enemy_snake, apples):
        score = 0.0
        score -= toroidal_dist(p, enemy_head) * 3.8
        score += flood * 1.2

        en_mob = self._enemy_mobility_after_my_move(p, my_snake, enemy_head, enemy_snake, apples)
        score += (4 - en_mob) * 5.5
        if en_mob <= 1:
            score += 18.0

        return score

    def _score_kill(self, p, enemy_head, flood, my_snake, enemy_snake, apples):
        score = 0.0
        score -= toroidal_dist(p, enemy_head) * 5.8

        en_mob = self._enemy_mobility_after_my_move(p, my_snake, enemy_head, enemy_snake, apples)
        score += (4 - en_mob) * 8.5
        if en_mob <= 1:
            score += 30.0
        if en_mob == 0:
            score += 60.0

        score += flood * 0.7
        return score

    def _score_flee(self, p, enemy_head, flood):
        center = (_GS // 2, _GS // 2)
        score = 0.0
        score += toroidal_dist(p, enemy_head) * 10.0
        score += flood * 2.0
        score -= toroidal_dist(p, center) * 0.1
        return score

    def _score_survive(self, p, flood, my_tail, enemy_tail):
        score = flood * 3.2
        if my_tail is not None:
            score -= toroidal_dist(p, my_tail) * 2.0
        if enemy_tail is not None:
            score -= toroidal_dist(p, enemy_tail) * 1.0
        return score

    # ---------------- MAIN ----------------

    def get_action(self, observation: dict) -> int:
        raw_grid = observation["grid"]
        apples = observation["apples"]

        head = observation["my_head"]
        enemy_head = observation["enemy_head"]
        my_len = observation["my_length"]
        enemy_len = observation["enemy_length"]

        length_diff = my_len - enemy_len
        enemy_dist = toroidal_dist(head, enemy_head)

        # parse bodies
        my_y, my_x = np.where(raw_grid == 2)
        en_y, en_x = np.where(raw_grid == 4)

        my_cells = set(zip(my_x.tolist(), my_y.tolist()))
        en_cells = set(zip(en_x.tolist(), en_y.tolist()))
        my_cells.discard(head)
        en_cells.discard(enemy_head)

        my_snake = reconstruct_snake(head, my_cells)
        enemy_snake = reconstruct_snake(enemy_head, en_cells)

        self._update_state(length_diff, enemy_dist)

        grid_strict = build_grid_strict(my_snake, enemy_snake)
        grid_smart = build_grid_smart(my_snake, enemy_snake, head, enemy_head, apples)

        opp = OPPOSITES.get(self.last_direction, -1)
        allow_aggressive_h2h = (my_len >= enemy_len + self.kill_margin)

        enemy_reach = self._enemy_reach_cells(enemy_head, enemy_snake, apples)
        obstacles = {enemy_head}
        if not allow_aggressive_h2h:
            obstacles |= enemy_reach

        safe_dirs = []
        dir_flood = {}

        for d in _DIRS:
            if d == opp and my_len > 1:
                continue

            p = next_pos(head, d)

            # Hard collision filter
            if self._is_immediate_collision(
                p, my_snake, enemy_snake, apples, enemy_head, my_len, enemy_len, allow_aggressive_h2h
            ):
                continue

            # Flood filter (dinamik, daha güvenli)
            pressure = 1.0 if enemy_dist > 10 else 1.25
            min_area = int(my_len * 1.9 * pressure)

            flood = flood_fill_count(grid_smart, p, obstacles)
            if flood < min_area:
                flood_strict = flood_fill_count(grid_strict, p, obstacles)
                if flood_strict < my_len:
                    continue

            # 2-step safety
            if not self._has_second_step_exit(
                d, head, my_snake, enemy_snake, apples, enemy_head, my_len, enemy_len, allow_aggressive_h2h
            ):
                if flood < my_len * 2.4:
                    continue

            # low-flood durumunda 3-step safety
            if flood < my_len * 3:
                if not self._has_third_step_exit(
                    d, head, my_snake, enemy_snake, apples, enemy_head, my_len, enemy_len, allow_aggressive_h2h
                ):
                    continue

            safe_dirs.append(d)
            dir_flood[d] = flood

        if not safe_dirs:
            # fallback: en az kötü yön
            fallback = {}
            for d in _DIRS:
                if d == opp and my_len > 1:
                    continue
                p = next_pos(head, d)
                if self._is_immediate_collision(
                    p, my_snake, enemy_snake, apples, enemy_head, my_len, enemy_len, False
                ):
                    fallback[d] = -10_000
                else:
                    fallback[d] = flood_fill_count(grid_smart, p, set())
            if fallback:
                best = max(fallback, key=fallback.get)
                self.last_direction = best
                return best
            return self.last_direction

        avg_flood = sum(dir_flood[d] for d in safe_dirs) / len(safe_dirs)
        effective_state = "SURVIVE" if avg_flood < my_len * 3 else self.state

        my_tail = my_snake[-1] if len(my_snake) > 2 else None
        enemy_tail = enemy_snake[-1] if len(enemy_snake) > 2 else None

        best_dir = None
        best_score = -1e18

        for d in safe_dirs:
            p = next_pos(head, d)
            flood = dir_flood[d]

            # hard survival override
            if flood < my_len:
                continue
            if (not allow_aggressive_h2h) and (p in enemy_reach):
                continue

            if effective_state == "HUNT":
                score = self._score_hunt(p, apples, enemy_head, flood, my_snake, enemy_snake)
            elif effective_state == "PRESS":
                score = self._score_press(p, enemy_head, flood, my_snake, enemy_snake, apples)
            elif effective_state == "KILL":
                score = self._score_kill(p, enemy_head, flood, my_snake, enemy_snake, apples)
            elif effective_state == "FLEE":
                score = self._score_flee(p, enemy_head, flood)
            else:
                score = self._score_survive(p, flood, my_tail, enemy_tail)

            # momentum
            if d == self.last_direction:
                score += 2.0 if effective_state in ("PRESS", "KILL") else 1.2

            if score > best_score:
                best_score = score
                best_dir = d

        # Eğer override yüzünden None olduysa flood max seç
        if best_dir is None:
            best_dir = max(safe_dirs, key=lambda d: dir_flood[d])

        # Finisher override (agresiflik korunur, ama self-flood eşiğiyle)
        if my_len >= enemy_len + self.kill_margin and len(safe_dirs) > 1:
            pick = best_dir
            pick_val = -1e18
            for d in safe_dirs:
                p = next_pos(head, d)
                en_mob = self._enemy_mobility_after_my_move(p, my_snake, enemy_head, enemy_snake, apples)

                val = 0.0
                val += dir_flood[d] * 0.6
                val += (4 - en_mob) * 7.0
                if en_mob <= 1 and dir_flood[d] >= my_len * 2.2:
                    val += 20.0
                if d == self.last_direction:
                    val += 1.0

                if val > pick_val:
                    pick_val = val
                    pick = d
            best_dir = pick

        self.last_direction = best_dir
        return best_dir