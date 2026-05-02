from collections import deque
import json
import time
import numpy as np

from src.agent import SnakeAgent

UP = 0
RIGHT = 1
DOWN = 2
LEFT = 3

OPPOSITES = {
    UP: DOWN,
    DOWN: UP,
    LEFT: RIGHT,
    RIGHT: LEFT,
}

GRID_SIZE = 50


class MLAgent1(SnakeAgent):
    def __init__(self, player_id: int) -> None:
        super().__init__(player_id)

        self.last_direction = RIGHT if player_id == 1 else LEFT
        self.prev_enemy_head = None

        # logging off for tournament speed
        self.enable_logging = False
        self.log_every = 1
        self.log_path = f"agent_log_p{player_id}.jsonl"

        # toroidal neighbors
        self.neighbors = {}
        for y in range(GRID_SIZE):
            for x in range(GRID_SIZE):
                self.neighbors[(x, y)] = {
                    UP: (x, (y - 1) % GRID_SIZE),
                    RIGHT: ((x + 1) % GRID_SIZE, y),
                    DOWN: (x, (y + 1) % GRID_SIZE),
                    LEFT: ((x - 1) % GRID_SIZE, y),
                }

    # =========================================================
    # Logging
    # =========================================================

    def _to_jsonable(self, obj):
        if isinstance(obj, dict):
            return {str(k): self._to_jsonable(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self._to_jsonable(v) for v in obj]
        if isinstance(obj, tuple):
            return [self._to_jsonable(v) for v in obj]
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    def _log(self, payload: dict) -> None:
        if not self.enable_logging:
            return

        step = payload.get("step", 0)
        if self.log_every > 1 and step % self.log_every != 0:
            return

        try:
            safe_payload = self._to_jsonable(payload)
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(safe_payload, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def _action_name(self, a: int) -> str:
        return {
            UP: "UP",
            RIGHT: "RIGHT",
            DOWN: "DOWN",
            LEFT: "LEFT",
        }.get(a, str(a))

    # =========================================================
    # Geometry / helpers
    # =========================================================

    def _dist(self, a: tuple[int, int], b: tuple[int, int]) -> int:
        dx = abs(a[0] - b[0])
        dy = abs(a[1] - b[1])
        dx = min(dx, GRID_SIZE - dx)
        dy = min(dy, GRID_SIZE - dy)
        return dx + dy

    def _infer_enemy_direction(
        self,
        prev_head: tuple[int, int] | None,
        cur_head: tuple[int, int],
        fallback: int,
    ) -> int:
        if prev_head is None:
            return fallback

        px, py = prev_head
        x, y = cur_head

        if (px + 1) % GRID_SIZE == x and py == y:
            return RIGHT
        if (px - 1) % GRID_SIZE == x and py == y:
            return LEFT
        if px == x and (py + 1) % GRID_SIZE == y:
            return DOWN
        if px == x and (py - 1) % GRID_SIZE == y:
            return UP

        return fallback

    def _copy_grid_with_heads(
        self,
        grid: np.ndarray,
        my_head: tuple[int, int],
        enemy_head: tuple[int, int],
        my_next: tuple[int, int],
        enemy_next: tuple[int, int],
    ) -> np.ndarray:
        new_grid = np.array(grid, copy=True)

        mx, my = my_head
        ex, ey = enemy_head
        nmx, nmy = my_next
        nex, ney = enemy_next

        if int(new_grid[my, mx]) == 1:
            new_grid[my, mx] = 2
        if int(new_grid[ey, ex]) == 3:
            new_grid[ey, ex] = 4

        new_grid[nmy, nmx] = 1
        new_grid[ney, nex] = 3
        return new_grid

    # =========================================================
    # BFS / flood fill
    # =========================================================

    def _compute_dist_map(
        self,
        starts: list[tuple[int, int]],
        grid: np.ndarray,
        blocked_values: set[int],
    ) -> np.ndarray:
        dist = np.full((GRID_SIZE, GRID_SIZE), np.inf, dtype=np.float32)
        q = deque()

        for x, y in starts:
            dist[y, x] = 0
            q.append((x, y))

        while q:
            cx, cy = q.popleft()
            base = dist[cy, cx]

            for _, (nx, ny) in self.neighbors[(cx, cy)].items():
                if grid[ny, nx] in blocked_values:
                    continue
                if dist[ny, nx] != np.inf:
                    continue
                dist[ny, nx] = base + 1
                q.append((nx, ny))

        return dist

    def _flood_fill(
        self,
        start: tuple[int, int],
        grid: np.ndarray,
        limit: int = 140,
    ) -> int:
        sx, sy = start
        if int(grid[sy, sx]) in (2, 3, 4):
            return 0

        visited = {start}
        q = deque([start])
        count = 0

        while q and count < limit:
            cur = q.popleft()
            count += 1

            for _, nxt in self.neighbors[cur].items():
                nx, ny = nxt
                if nxt in visited:
                    continue
                if int(grid[ny, nx]) in (2, 4):
                    continue
                visited.add(nxt)
                q.append(nxt)

        return count

    def _local_freedom(self, pos: tuple[int, int], grid: np.ndarray) -> int:
        cnt = 0
        for _, (nx, ny) in self.neighbors[pos].items():
            if int(grid[ny, nx]) not in (2, 3, 4):
                cnt += 1
        return cnt

    # =========================================================
    # Move generation / threats
    # =========================================================

    def _valid_moves(
        self,
        head: tuple[int, int],
        direction: int,
        grid: np.ndarray,
    ) -> list[int]:
        valid = []
        for action in (UP, RIGHT, DOWN, LEFT):
            if action == OPPOSITES[direction]:
                continue
            nx, ny = self.neighbors[head][action]
            if int(grid[ny, nx]) in (2, 3, 4):
                continue
            valid.append(action)
        return valid if valid else [direction]

    def _enemy_valid_moves(
        self,
        enemy_head: tuple[int, int],
        enemy_direction: int,
        grid: np.ndarray,
    ) -> list[int]:
        valid = []
        for action in (UP, RIGHT, DOWN, LEFT):
            if action == OPPOSITES[enemy_direction]:
                continue
            nx, ny = self.neighbors[enemy_head][action]
            if int(grid[ny, nx]) in (1, 2, 4):
                continue
            valid.append(action)
        return valid if valid else [enemy_direction]

    def _enemy_threat_cells(
        self,
        enemy_head: tuple[int, int],
        enemy_direction: int,
        grid: np.ndarray,
    ) -> set[tuple[int, int]]:
        threat = set()
        for action in self._enemy_valid_moves(enemy_head, enemy_direction, grid):
            threat.add(self.neighbors[enemy_head][action])
        return threat

    # =========================================================
    # Apple logic
    # =========================================================

    def _classify_apples(
        self,
        apples: list[tuple[int, int]],
        my_dist: np.ndarray,
        enemy_dist: np.ndarray,
    ):
        claimable = []
        contested = []
        lost = []

        for ax, ay in apples:
            md = my_dist[ay, ax]
            ed = enemy_dist[ay, ax]

            if np.isinf(md):
                continue

            if np.isinf(ed) or md < ed:
                claimable.append((ax, ay))
            elif md == ed:
                contested.append((ax, ay))
            else:
                lost.append((ax, ay))

        return claimable, contested, lost

    def _best_target_dist_map(
        self,
        apples: list[tuple[int, int]],
        my_dist: np.ndarray,
        enemy_dist: np.ndarray,
        my_length: int,
        enemy_length: int,
        step: int,
        grid: np.ndarray,
    ) -> tuple[np.ndarray, dict]:
        claimable, contested, lost = self._classify_apples(apples, my_dist, enemy_dist)

        behind = my_length < enemy_length
        late = step >= 700

        targets = []
        reason = "fallback_all"

        if claimable:
            targets.extend(claimable)
            reason = "claimable_only"

        if not targets and contested:
            targets.extend(contested)
            reason = "contested_only"
        elif contested and (behind or late):
            targets.extend(contested)
            reason = "claimable_plus_contested"

        if not targets:
            targets = apples
            reason = "all_apples"

        dist_map = self._compute_dist_map(targets, grid, blocked_values={2, 3, 4})
        meta = {
            "claimable": claimable,
            "contested": contested,
            "lost": lost,
            "targets": targets,
            "target_reason": reason,
        }
        return dist_map, meta

    # =========================================================
    # Modes
    # =========================================================

    def _choose_mode(
        self,
        step: int,
        my_length: int,
        enemy_length: int,
        enemy_distance: int,
        my_space: int,
        enemy_space: int,
        enemy_free: int,
    ) -> str:
        length_diff = my_length - enemy_length

        if length_diff >= 3 and enemy_distance <= 5 and (enemy_space <= 15 or enemy_free <= 2):
            return "kill"

        if length_diff >= 2 and enemy_distance <= 6 and enemy_space < my_space:
            return "pressure"

        if step >= 700 and length_diff < 0:
            return "pressure"

        return "collect"

    # =========================================================
    # Main API
    # =========================================================

    def get_action(self, observation: dict) -> int:
        t0 = time.perf_counter()

        try:
            head = tuple(observation["my_head"])
            enemy_head = tuple(observation["enemy_head"])
            grid = observation["grid"]
            apples = [tuple(a) for a in observation["apples"]]
            my_length = int(observation["my_length"])
            enemy_length = int(observation["enemy_length"])
            step = int(observation["step"])

            enemy_direction = self._infer_enemy_direction(
                self.prev_enemy_head,
                enemy_head,
                LEFT if self.player_id == 1 else RIGHT,
            )

            my_dist = self._compute_dist_map([head], grid, blocked_values={2, 3, 4})
            enemy_dist = self._compute_dist_map([enemy_head], grid, blocked_values={1, 2, 4})

            my_space_now = self._flood_fill(head, grid, limit=140)
            enemy_space_now = self._flood_fill(enemy_head, grid, limit=140)
            enemy_free_now = self._local_freedom(enemy_head, grid)
            enemy_distance = self._dist(head, enemy_head)

            mode = self._choose_mode(
                step=step,
                my_length=my_length,
                enemy_length=enemy_length,
                enemy_distance=enemy_distance,
                my_space=my_space_now,
                enemy_space=enemy_space_now,
                enemy_free=enemy_free_now,
            )

            target_dist, apple_meta = self._best_target_dist_map(
                apples=apples,
                my_dist=my_dist,
                enemy_dist=enemy_dist,
                my_length=my_length,
                enemy_length=enemy_length,
                step=step,
                grid=grid,
            )

            enemy_threat = self._enemy_threat_cells(enemy_head, enemy_direction, grid)

            best_action = self.last_direction
            best_score = -float("inf")

            my_moves = self._valid_moves(head, self.last_direction, grid)
            enemy_moves = self._enemy_valid_moves(enemy_head, enemy_direction, grid)

            move_logs = []

            for action in my_moves:
                nx, ny = self.neighbors[head][action]
                cell = int(grid[ny, nx])

                if cell in (2, 3, 4):
                    continue

                score = 0.0

                if cell == 5:
                    score += 450.0 if mode == "collect" else 260.0

                d_target = target_dist[ny, nx]
                if np.isinf(d_target):
                    score -= 150000.0
                else:
                    if mode == "collect":
                        score -= 1700.0 * d_target
                    elif mode == "pressure":
                        score -= 1000.0 * d_target
                    else:
                        score -= 500.0 * d_target

                worst_enemy_space = 10**9
                best_enemy_space = -1
                enemy_contact_risk = False

                for ea in enemy_moves:
                    exn, eyn = self.neighbors[enemy_head][ea]

                    if (nx, ny) == (exn, eyn):
                        enemy_contact_risk = True

                    sim_grid = self._copy_grid_with_heads(
                        grid=grid,
                        my_head=head,
                        enemy_head=enemy_head,
                        my_next=(nx, ny),
                        enemy_next=(exn, eyn),
                    )

                    es = self._flood_fill((exn, eyn), sim_grid, limit=90)
                    if es < worst_enemy_space:
                        worst_enemy_space = es
                    if es > best_enemy_space:
                        best_enemy_space = es

                my_space = self._flood_fill((nx, ny), grid, limit=140)
                my_free = self._local_freedom((nx, ny), grid)

                if my_space < my_length + 2:
                    score -= 1_000_000.0
                else:
                    score += 8.0 * my_space

                if my_free <= 1:
                    score -= 250000.0
                elif my_free == 2:
                    score -= 5000.0
                else:
                    score += 100.0 * my_free

                in_enemy_threat = (nx, ny) in enemy_threat
                if in_enemy_threat:
                    if my_length > enemy_length:
                        score -= 1200.0
                    else:
                        score -= 8000.0

                if mode == "collect":
                    score -= 2.0 * max(0, worst_enemy_space - 40)

                elif mode == "pressure":
                    d_enemy_next = self._dist((nx, ny), enemy_head)
                    score -= 160.0 * d_enemy_next
                    score -= 35.0 * best_enemy_space
                    score -= 80.0 * worst_enemy_space

                    if enemy_free_now <= 2:
                        score += 12000.0

                else:  # kill
                    d_enemy_next = self._dist((nx, ny), enemy_head)
                    score -= 220.0 * d_enemy_next
                    score -= 90.0 * best_enemy_space
                    score -= 180.0 * worst_enemy_space

                    if worst_enemy_space <= 10:
                        score += 18000.0
                    if best_enemy_space <= 15:
                        score += 8000.0
                    if enemy_free_now <= 2:
                        score += 14000.0

                    if enemy_contact_risk:
                        if my_length > enemy_length and step >= 500:
                            score -= 100000.0
                        elif my_length < enemy_length or step >= 750:
                            score += 20000.0
                        else:
                            score -= 5000.0

                if step >= 700:
                    if my_length > enemy_length:
                        score += 1000.0
                        score += 3.0 * my_space
                    elif my_length < enemy_length:
                        if not np.isinf(d_target):
                            score -= 400.0 * d_target

                if action == self.last_direction:
                    score += 40.0

                move_logs.append({
                    "action": action,
                    "action_name": self._action_name(action),
                    "next_pos": [nx, ny],
                    "cell": cell,
                    "score": score,
                    "target_dist": None if np.isinf(d_target) else float(d_target),
                    "my_space": my_space,
                    "my_free": my_free,
                    "enemy_best_space": best_enemy_space,
                    "enemy_worst_space": worst_enemy_space,
                    "enemy_contact_risk": enemy_contact_risk,
                    "is_apple": cell == 5,
                    "in_enemy_threat": in_enemy_threat,
                })

                if score > best_score:
                    best_score = score
                    best_action = action

            if best_score == -float("inf"):
                for action in (UP, RIGHT, DOWN, LEFT):
                    if action == OPPOSITES.get(self.last_direction):
                        continue
                    nx, ny = self.neighbors[head][action]
                    if int(grid[ny, nx]) not in (2, 3, 4):
                        best_action = action
                        break

            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            self._log({
                "step": step,
                "player_id": self.player_id,
                "mode": mode,
                "elapsed_ms": elapsed_ms,
                "head": list(head),
                "enemy_head": list(enemy_head),
                "my_length": my_length,
                "enemy_length": enemy_length,
                "enemy_distance": enemy_distance,
                "my_space_now": my_space_now,
                "enemy_space_now": enemy_space_now,
                "enemy_free_now": enemy_free_now,
                "apples": [list(a) for a in apples],
                "claimable": [list(a) for a in apple_meta["claimable"]],
                "contested": [list(a) for a in apple_meta["contested"]],
                "lost": [list(a) for a in apple_meta["lost"]],
                "targets": [list(a) for a in apple_meta["targets"]],
                "target_reason": apple_meta["target_reason"],
                "enemy_threat": [list(a) for a in sorted(enemy_threat)],
                "moves": move_logs,
                "chosen_action": best_action,
                "chosen_action_name": self._action_name(best_action),
                "best_score": best_score,
            })

            self.prev_enemy_head = enemy_head
            self.last_direction = best_action
            return best_action

        except Exception:
            return self.last_direction