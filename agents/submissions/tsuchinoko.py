"""
Denial agent — survive first, then steal the opponent's best apple.

Priority stack (hard, not weighted):
  P0  NEVER get trapped — every candidate must pass flood-fill >= body length
  P1  Compute A* distance for BOTH snakes to ALL 3 apples
  P2  Identify which apple the opponent would naturally go for (their closest)
  P3  If we can reach that apple before them → steal it (deny + grow)
  P4  Otherwise take the apple we're closest to
  P5  Re-evaluate every tick (opponent moved, new apple may have spawned)

The key insight: denying the opponent their best apple is worth more than
taking our own best apple, because it simultaneously starves them AND feeds us.

Drop into snake-app/teams/ — fully self-contained.
"""

import heapq
import numpy as np
from collections import deque

from src.agent import SnakeAgent
from src.game import (
    UP,
    RIGHT,
    DOWN,
    LEFT,
    DIRECTION_VECTORS,
    GRID_SIZE,
    OPPOSITES,
)

_G = GRID_SIZE
_D = ((0, -1), (1, 0), (0, 1), (-1, 0))


class DenyAgent(SnakeAgent):

    SAFETY_MULT = 1.15  # area must be >= length × this
    ENEMY_PATH_COST = 10.0  # A* penalty for cells adjacent to enemy head

    def __init__(self, player_id: int) -> None:
        super().__init__(player_id)
        self.last_dir = RIGHT if player_id == 1 else LEFT

    # ================================================================
    #  MAIN
    # ================================================================

    def get_action(self, observation: dict) -> int:
        grid = observation["grid"]
        head = observation["my_head"]
        e_hd = observation["enemy_head"]
        apples = observation["apples"]
        my_len = observation["my_length"]
        e_len = observation["enemy_length"]
        step = observation["step"]

        legal = [a for a in (UP, RIGHT, DOWN, LEFT) if a != OPPOSITES[self.last_dir]]
        enemy_next = _enemy_possible(e_hd, grid)
        obstacles = _obstacle_set(grid)
        cost_map = _build_cost(enemy_next, self.ENEMY_PATH_COST)
        threshold = max(my_len * self.SAFETY_MULT, my_len + 1)

        # ── P1  A* distances for both snakes to every apple ──

        my_dists = []  # (dist, path, apple_index)
        e_dists = []  # (dist, apple_index)

        for i, apple in enumerate(apples):
            p = _astar(head, apple, obstacles, cost_map)
            my_dists.append((len(p) - 1 if p else 9999, p, i))

            ep = _astar(e_hd, apple, obstacles, cost_map)
            e_dists.append((len(ep) - 1 if ep else 9999, i))

        # ── P2  Which apple would the opponent naturally target? ──

        e_dists_sorted = sorted(e_dists, key=lambda x: x[0])
        enemy_best_idx = e_dists_sorted[0][1]
        enemy_best_d = e_dists_sorted[0][0]

        # ── P3 / P4  Build apple priority order ──
        #   Rule: if we can reach the enemy's best apple before them → steal it
        #   Otherwise take our closest reachable apple
        #   Then fill with remaining apples

        my_to_enemy_best = next(d for d, p, i in my_dists if i == enemy_best_idx)

        apple_order = []

        if my_to_enemy_best <= enemy_best_d + 1:
            # we can contest / steal their apple
            apple_order.append(enemy_best_idx)

        # add our closest apples (excluding already added)
        for d, p, i in sorted(my_dists, key=lambda x: x[0]):
            if i not in apple_order:
                apple_order.append(i)

        # ── Try apples in priority order, pick first safe step ──

        chosen_action = None

        for idx in apple_order:
            dist, path, _ = my_dists[idx]
            if path is None or len(path) < 2:
                continue

            first = path[1]
            action = _step_action(head, first)
            if action is None or action not in legal:
                continue

            nx, ny = first
            if grid[ny, nx] in (2, 4):
                continue

            # P0  TRAP CHECK — hard gate
            area = _safe_flood(nx, ny, grid, enemy_next, int(my_len * 4 + 80))
            if area < threshold:
                continue

            chosen_action = action
            break

        # ── Fallback: space-maximise with apple tiebreak ──

        if chosen_action is None:
            chosen_action = self._fallback(
                head, legal, grid, enemy_next, apples, my_len, e_hd
            )

        self.last_dir = chosen_action
        return chosen_action

    # ================================================================
    #  FALLBACK
    # ================================================================

    def _fallback(self, head, legal, grid, enemy_next, apples, my_len, e_hd):
        best_sc = float("-inf")
        best_a = self.last_dir

        for action in legal:
            dx, dy = DIRECTION_VECTORS[action]
            nx, ny = (head[0] + dx) % _G, (head[1] + dy) % _G

            if grid[ny, nx] in (2, 4):
                if -900000 > best_sc:
                    best_sc, best_a = -900000, action
                continue

            area = _safe_flood(nx, ny, grid, enemy_next, my_len * 4 + 80)
            sc = 0.0

            if area < my_len:
                sc = -500000 + area
            else:
                sc += area * 3.0

                if (nx, ny) in enemy_next:
                    sc -= 5000

                ed = _td(nx, ny, e_hd[0], e_hd[1])
                if ed <= 1:
                    sc -= 2000

                if grid[ny, nx] == 5:
                    sc += 1000

                if apples:
                    sc -= min(_td(nx, ny, ax, ay) for ax, ay in apples) * 10

            if sc > best_sc:
                best_sc, best_a = sc, action

        return best_a


# ====================================================================
#  A*
# ====================================================================


def _astar(start, goal, obstacles, cost_map):
    cnt = 0
    heap = [(_th(start, goal), 0.0, cnt, start)]
    came = {}
    g_sc = {start: 0.0}

    while heap and cnt < 3500:
        _, g, _, cur = heapq.heappop(heap)
        if cur == goal:
            path = [cur]
            while cur in came:
                cur = came[cur]
                path.append(cur)
            return path[::-1]
        for ddx, ddy in _D:
            nb = ((cur[0] + ddx) % _G, (cur[1] + ddy) % _G)
            if nb in obstacles:
                continue
            ng = g + 1.0 + cost_map[nb[1], nb[0]]
            if nb not in g_sc or ng < g_sc[nb]:
                g_sc[nb] = ng
                came[nb] = cur
                cnt += 1
                heapq.heappush(heap, (ng + _th(nb, goal), ng, cnt, nb))
    return None


def _th(a, b):
    return min(abs(a[0] - b[0]), _G - abs(a[0] - b[0])) + min(
        abs(a[1] - b[1]), _G - abs(a[1] - b[1])
    )


# ====================================================================
#  HELPERS
# ====================================================================


def _obstacle_set(grid):
    ys, xs = np.where((grid == 2) | (grid == 4))
    return set(zip(xs.tolist(), ys.tolist()))


def _build_cost(enemy_next, penalty):
    c = np.zeros((_G, _G), dtype=np.float32)
    for ex, ey in enemy_next:
        c[ey, ex] += penalty
    return c


def _enemy_possible(e_hd, grid):
    out = set()
    for dx, dy in _D:
        nx, ny = (e_hd[0] + dx) % _G, (e_hd[1] + dy) % _G
        if grid[ny, nx] not in (3, 4):
            out.add((nx, ny))
    return out


def _step_action(fr, to):
    for a in (UP, RIGHT, DOWN, LEFT):
        dx, dy = DIRECTION_VECTORS[a]
        if ((fr[0] + dx) % _G, (fr[1] + dy) % _G) == to:
            return a
    return None


def _safe_flood(sx, sy, grid, enemy_next, limit):
    vis = np.zeros((_G, _G), dtype=bool)
    vis[sy, sx] = True
    for ex, ey in enemy_next:
        if (ex, ey) != (sx, sy):
            vis[ey, ex] = True
    q = deque([(sx, sy)])
    c = 0
    while q and c < limit:
        cx, cy = q.popleft()
        c += 1
        for ddx, ddy in _D:
            nnx, nny = (cx + ddx) % _G, (cy + ddy) % _G
            if not vis[nny, nnx] and grid[nny, nnx] in (0, 5):
                vis[nny, nnx] = True
                q.append((nnx, nny))
    return c


def _td(x1, y1, x2, y2):
    return min(abs(x1 - x2), _G - abs(x1 - x2)) + min(abs(y1 - y2), _G - abs(y1 - y2))
