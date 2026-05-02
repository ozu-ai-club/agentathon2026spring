from collections import deque
from typing import Tuple, Optional, Set

from src.agent import SnakeAgent
from src.game import UP, RIGHT, DOWN, LEFT, DIRECTION_VECTORS, GRID_SIZE, OPPOSITES


class MyAgent(SnakeAgent):
    """
    Anti-greedy agent.

    Goal:
    - Beat greedy agent reliably
    - Prefer safe space over blind apple chasing
    - Avoid obvious head-on draws
    - Race for apples only when favorable
    """

    def __init__(self, player_id: int) -> None:
        super().__init__(player_id)
        self.last_direction = RIGHT if player_id == 1 else LEFT
        # track recent inferred enemy directions to adapt to behavior
        self.enemy_dir_history = deque(maxlen=6)
        # track recent enemy commitment toward apples
        self.enemy_commit_history = deque(maxlen=6)
        # opponent style state with simple hysteresis/confidence
        self.opp_style = "neutral"
        self.opp_confidence = 0

    def get_action(self, observation: dict) -> int:
        grid = observation["grid"]
        my_head = observation["my_head"]
        enemy_head = observation["enemy_head"]
        apples = observation["apples"]
        my_len = observation.get("my_length", 3)
        enemy_len = observation.get("enemy_length", None)
        step = observation.get("step", 0)
        
        # Predict greedy enemy move (used for safety)
        enemy_next = self._predict_greedy_enemy_move(observation)

        # Build set of cells the enemy could move into next (for hard filtering)
        enemy_possible = set(self._next_pos(enemy_head, a) for a in (UP, RIGHT, DOWN, LEFT))

        # --- Greedy commitment detection: is enemy clearly moving toward an apple? ---
        enemy_nearest_apple = None
        enemy_dist = None
        enemy_next_dist = None
        if apples:
            enemy_nearest_apple = min(apples, key=lambda a: self._toroidal_dist(enemy_head, a))
            enemy_dist = self._toroidal_dist(enemy_head, enemy_nearest_apple)
            if enemy_next is not None:
                enemy_next_dist = self._toroidal_dist(enemy_next, enemy_nearest_apple)
            else:
                enemy_next_dist = enemy_dist
            # commitment if predicted next is closer to apple
            commit = enemy_next_dist < enemy_dist
            self.enemy_commit_history.append(1 if commit else 0)
        else:
            self.enemy_commit_history.append(0)

        commit_rate = (sum(self.enemy_commit_history) / len(self.enemy_commit_history)) if len(self.enemy_commit_history) > 0 else 0.0
        # commit_rate closer to 1 means enemy actively moves toward apples repeatedly

        # --- Adaptation layer: infer opponent style from recent inferred directions ---
        enemy_dir = self._infer_enemy_direction(grid, enemy_head)
        # record whatever we inferred (None allowed)
        self.enemy_dir_history.append(enemy_dir)
        hist = list(self.enemy_dir_history)
        non_none = [d for d in hist if d is not None]

        # Candidate style based on measured stability of inferred directions
        candidate_style = "neutral"
        if len(non_none) >= 3:
            changes = sum(1 for i in range(1, len(non_none)) if non_none[i] != non_none[i - 1])
            stability = 1.0 - (changes / (len(non_none) - 1)) if len(non_none) > 1 else 1.0
            if stability >= 0.66:
                candidate_style = "greedy_like"
            elif stability <= 0.33:
                candidate_style = "random_like"

        # Hysteresis / confidence update (keeps mode from flipping too easily)
        # Map candidate to numeric signal: greedy=+1, neutral=0, random=-1
        signal = 0
        if candidate_style == "greedy_like":
            signal = 1
        elif candidate_style == "random_like":
            signal = -1

        # Update confidence and clamp
        self.opp_confidence = max(-6, min(6, self.opp_confidence + signal))

        # Determine effective mode from confidence with thresholds
        if self.opp_confidence >= 3:
            opp_style = "greedy_like"
        elif self.opp_confidence <= -3:
            opp_style = "random_like"
        else:
            opp_style = "neutral"

        # store persistent style
        self.opp_style = opp_style

        # Note: random-like safety will only apply when confidence is clearly negative

        # --- Mode selection (tempo, stability, closure) with hysteresis ---
        # Compute local area for our head to detect tight spaces
        try:
            my_area = self._flood_fill_area(start=my_head, grid=grid, blocked_extra={enemy_head} if enemy_next is None else {enemy_head, enemy_next})
        except Exception:
            my_area = 9999

        # Closure trigger: large lead or very large size or small immediate free area
        closure_trigger = False
        if enemy_len is not None and (my_len >= enemy_len + 8):
            closure_trigger = True
        if my_len >= 22:
            closure_trigger = True
        if my_area < 8:
            closure_trigger = True

        # Determine candidate mode from confidence/style
        candidate_mode = None
        if closure_trigger:
            candidate_mode = "closure"
        elif self.opp_confidence >= 3:
            candidate_mode = "tempo"
        elif self.opp_confidence <= -3:
            candidate_mode = "stability"
        else:
            candidate_mode = None

        # Hysteresis for mode switching: avoid flipping to stability/tempo unless candidate strong
        if candidate_mode is None:
            mode = self.opp_style if self.opp_style in ("greedy_like", "random_like") else getattr(self, 'mode', 'tempo')
        else:
            # closure always applies immediately; tempo/stability require confidence (already ensured)
            mode = candidate_mode

        # persist mode
        self.mode = mode

        # Default parameter values
        adjacency_radius = 1
        adjacency_penalty = 200
        area_boost = 1.0
        kill_threshold = 1
        apple_aggression = 1.0
        allow_enemy_adjacency = False

        # Mode-specific adjustments (clear separation)
        if mode == "tempo":
            # Aggressive/tempo: contest apples, allow safe adjacency, punish greedy flows
            adjacency_radius = 1
            adjacency_penalty = 100
            area_boost = 0.9
            kill_threshold = 2
            apple_aggression = 1.8
            allow_enemy_adjacency = True
        elif mode == "stability":
            # Defensive/stable: avoid risk, prefer space
            adjacency_radius = 2
            adjacency_penalty = 450
            area_boost = 1.6
            kill_threshold = 0
            apple_aggression = 0.8
            allow_enemy_adjacency = False
        elif mode == "closure":
            # Closure mode: protect winning lead / avoid traps
            adjacency_radius = 2
            adjacency_penalty = 500
            area_boost = 2.0
            kill_threshold = 0
            apple_aggression = 0.5
            allow_enemy_adjacency = False

        # Keep random-like late-game override behaviour: if we're far ahead vs random-like, allow some aggression
        if mode == "stability" and enemy_len is not None and my_len >= enemy_len + 8:
            # enable opportunistic moves but remain cautious
            adjacency_radius = 1
            adjacency_penalty = 150
            area_boost = 1.0
            kill_threshold = 1
            apple_aggression = 1.2
            allow_enemy_adjacency = True

        # --- Closure safety tuning (new, minimal changes) ---
        # Parameters that make closure mode strongly prefer mobility and avoid tunnels/corridors
        closure_corridor_threshold = 2       # depth at which a chain is considered a tunnel
        closure_corridor_penalty = 350       # penalty per corridor depth unit
        closure_ownfree_penalty = 900        # penalty for leaving <=1 immediate continuation
        closure_area_min = 6                 # require reasonable local area
        closure_pressure_scale = 0.25        # scale opponent-pressure importance in closure
        closure_apple_scale = 0.2            # scale apple priority in closure

        # --- Early-game anti-greedy opening (compact, conservative) ---
        # Active only in early steps vs confidently greedy opponents to contest apples safely.
        opening_active = False
        opening_step_limit = 80
        opening_min_step = 4
        opening_enemy_apple_dist = 6
        if (step <= opening_step_limit and step >= opening_min_step and opp_style == "greedy_like" and commit_rate > 0.5 and enemy_nearest_apple is not None):
            # enemy committed to a fairly nearby apple
            if self._toroidal_dist(enemy_head, enemy_nearest_apple) <= opening_enemy_apple_dist:
                opening_active = True

        # If opening is active, bias parameters toward safe tempo contesting
        if opening_active:
            # be slightly more willing to contest adjacency early when safe
            adjacency_penalty = min(adjacency_penalty, 60)
            allow_enemy_adjacency = True
            # treat apples as closer to incentivize contesting
            apple_aggression = max(apple_aggression, 2.5)
            # raise kill threshold to allow controlled trapping attempts
            kill_threshold = max(kill_threshold, 2)
            # modestly reduce area boost so we contest slightly more
            area_boost = max(0.8, area_boost * 0.95)
        
        # Early-game tempo commitment vs greedy-like opponents (compact, conservative)
        # Active only in the first ~40 steps to improve tempo and contest apples safely
        early_tempo_pressure_scale = 1.0
        early_tempo = False
        if step < 40 and opp_style == "greedy_like" and commit_rate > 0.35:
            # enable early tempo behavior: be more willing to contest apples and pressure replies
            early_tempo = True
            apple_aggression = max(apple_aggression, 3.0)
            # slightly reduce space bias to favor tempo
            area_boost = area_boost * 0.85
            # allow controlled adjacency in openings and lower adjacency penalty cap
            allow_enemy_adjacency = True
            adjacency_penalty = min(adjacency_penalty, 80)
            kill_threshold = max(kill_threshold, 2)
            early_tempo_pressure_scale = 1.5

        # baseline opponent freedom (before our move)
        baseline_enemy_free = self._count_free_neighbors(pos=enemy_head, grid=grid, blocked_extra=set())

        candidates = []  # list of dicts with named components

        for action in (UP, RIGHT, DOWN, LEFT):
            # Disallow immediate reversal
            if action == OPPOSITES.get(self.last_direction):
                continue

            nx, ny = self._next_pos(my_head, action)
            next_pos = (nx, ny)
            cell = grid[ny, nx]

            # Immediate death -> skip
            if cell == 2 or cell == 4:
                continue

            # Avoid moving into cell predicted for enemy (hard filter)
            if enemy_next is not None and next_pos == enemy_next:
                continue

            # Distance to enemy head
            enemy_prox = self._toroidal_dist(next_pos, enemy_head)
            is_enemy_adjacent = next_pos in enemy_possible
            is_enemy_near = enemy_prox <= adjacency_radius

            # Compute heuristics components
            area = self._flood_fill_area(start=next_pos, grid=grid,
                                          blocked_extra={enemy_head} if enemy_next is None else {enemy_head, enemy_next})
            own_free = self._count_free_neighbors(pos=next_pos, grid=grid,
                                                  blocked_extra={enemy_head} if enemy_next is None else {enemy_head, enemy_next})
            # Estimate opponent freedom after we occupy next_pos
            enemy_free_after = self._count_free_neighbors(pos=enemy_head, grid=grid, blocked_extra={next_pos})

            # Pressure estimate: how many opponent replies are removed by this move (simple local approx)
            opp_pressure = max(0, baseline_enemy_free - enemy_free_after)

            # Small finisher bonus if opponent is left with <=1 safe replies and our move is not self-trapping
            opp_finisher = (enemy_free_after <= 1) and (area > 2)

            # Kill opportunity: we leave opponent with <= kill_threshold moves and we keep at least 2 free cells
            kill_opportunity = (enemy_free_after <= kill_threshold) and (own_free > 1)

            # Apple distance (toroidal)
            apple_dist = self._toroidal_dist(next_pos, min(apples, key=lambda a: self._toroidal_dist(next_pos, a))) if apples else 9999

            # Deny detection: would this move put us closer to the enemy's nearest apple than the enemy?
            denies_enemy_apple = False
            if enemy_nearest_apple is not None:
                if self._toroidal_dist(next_pos, enemy_nearest_apple) < (enemy_next_dist if enemy_next_dist is not None else enemy_dist):
                    denies_enemy_apple = True

            candidate = {
                "action": action,
                "next_pos": next_pos,
                "cell": cell,
                "area": area,
                "own_free": own_free,
                "enemy_free_after": enemy_free_after,
                "kill_opportunity": kill_opportunity,
                "apple_dist": apple_dist,
                "is_enemy_adjacent": is_enemy_adjacent,
                "is_enemy_near": is_enemy_near,
                "denies_enemy_apple": denies_enemy_apple,
                "opp_pressure": opp_pressure,
                "opp_finisher": opp_finisher,
            }

            # Hard rule: forbid cells that are too close to the enemy head unless kill_opportunity
            # In greedy mode we allow controlled adjacency if allowed; in random mode we remain strict
            if is_enemy_near and not kill_opportunity and not allow_enemy_adjacency:
                continue

            candidates.append(candidate)

        # If no candidate (all filtered), relax adjacency rule as fallback
        if not candidates:
            for action in (UP, RIGHT, DOWN, LEFT):
                if action == OPPOSITES.get(self.last_direction):
                    continue
                nx, ny = self._next_pos(my_head, action)
                next_pos = (nx, ny)
                cell = grid[ny, nx]
                if cell == 2 or cell == 4:
                    continue
                # allow fallback move
                candidates.append({
                    "action": action,
                    "next_pos": next_pos,
                    "cell": cell,
                    "area": self._flood_fill_area(start=next_pos, grid=grid),
                    "own_free": self._count_free_neighbors(pos=next_pos, grid=grid),
                    "enemy_free_after": self._count_free_neighbors(pos=enemy_head, grid=grid, blocked_extra={next_pos}),
                    "kill_opportunity": False,
                    "apple_dist": self._toroidal_dist(next_pos, min(apples, key=lambda a: self._toroidal_dist(next_pos, a))) if apples else 9999,
                    "is_enemy_adjacent": next_pos in enemy_possible,
                    "is_enemy_near": self._toroidal_dist(next_pos, enemy_head) <= adjacency_radius,
                    "denies_enemy_apple": False,
                    "opp_pressure": 0,
                    "opp_finisher": False,
                })
            if not candidates:
                # nothing legal - keep going straight
                return self.last_direction

        # Priority ordering: immediate survival already enforced by filters
        # 1) Kill opportunity
        kills = [c for c in candidates if c["kill_opportunity"]]
        if kills:
            # prefer kills that also deny apples (when enemy is committing), then retention of own space
            if opp_style == "greedy_like" and commit_rate > 0.4:
                kills.sort(key=lambda c: (-(1 if c.get("denies_enemy_apple", False) else 0), - (1 if c["enemy_free_after"]==0 else 0), c["own_free"], -c["apple_dist"]))
            else:
                kills.sort(key=lambda c: ( - (1 if c["enemy_free_after"]==0 else 0), c["own_free"], -c["apple_dist"]))
            chosen = kills[0]["action"]
            self.last_direction = chosen
            return chosen

        # 2) Safe apple pursuit (early & mid game)
        if my_len < 12:
            # prefer smallest apple_dist more aggressively for greedy-like opponents
            # apple_aggression >1 => treat apples as relatively closer (we divide dist by aggression)
            # if enemy is strongly committing to apples and we're in greedy mode, prefer moves that deny them
            if opening_active:
                # Opening mode: strongly prefer denying committed apples and pressure replies,
                # but keep only safe moves (own_free and small corridor check already enforced later).
                candidates.sort(key=lambda c: ((0 if c.get("denies_enemy_apple", False) else 1), c["apple_dist"] / apple_aggression, -c.get("opp_pressure", 0) * 2, -c["own_free"] * area_boost, -c["area"] * area_boost))
            elif opp_style == "greedy_like" and commit_rate > 0.4:
                candidates.sort(key=lambda c: ((0 if c.get("denies_enemy_apple", False) else 1), c["apple_dist"] / apple_aggression, -c.get("opp_pressure",0), -c["own_free"] * area_boost, -c["area"] * area_boost))
            else:
                candidates.sort(key=lambda c: (c["apple_dist"] / apple_aggression, -c.get("opp_pressure",0), -c["own_free"] * area_boost, -c["area"] * area_boost))
            chosen = candidates[0]["action"]
            self.last_direction = chosen
            return chosen

        # Dominance override: choose clearly dominant safe moves before normal late-game scoring
        dominance_candidates = []
        # thresholds (kept conservative)
        dominance_area_thresh = 14
        dominance_corridor_thresh = 1
        dominance_enemy_free_thresh = 1
        for c in candidates:
            # safety & mobility checks
            if c["own_free"] < 2:
                continue
            if c["is_enemy_adjacent"]:
                continue
            if c["area"] < dominance_area_thresh:
                continue
            # pressure/advantage check: leave opponent cramped
            if c["enemy_free_after"] > dominance_enemy_free_thresh:
                continue

            # corridor check
            corridor_depth = self._corridor_depth(start=c["next_pos"], grid=grid,
                                                  blocked_extra={enemy_head} if enemy_next is None else {enemy_head, enemy_next},
                                                  max_depth=6)
            if corridor_depth > dominance_corridor_thresh:
                continue

            # low immediate risk and good space — candidate is dominant
            dominance_candidates.append((c["area"], c["own_free"], -c["enemy_free_after"], c))

        if dominance_candidates:
            # prefer larger area then more own_free then lower enemy_free_after
            dominance_candidates.sort(reverse=True)
            chosen = dominance_candidates[0][3]["action"]
            self.last_direction = chosen
            return chosen

        # 3) Late game: prioritize safe space control but still consider apples (secondary)
        # Score components clearly named for readability
        scored = []
        for c in candidates:
            # small reward for moves that reduce opponent freedom
            opp_delta = self._count_free_neighbors(pos=enemy_head, grid=grid, blocked_extra=set()) - c["enemy_free_after"]
            kill_score = opp_delta * (60 if opp_style == "greedy_like" else 50)

            # apple multiplier differs by mode; grant extra bonus for denying apples when greedy commits
            apple_mult = -22 if opp_style == "greedy_like" else -8
            apple_score = c["apple_dist"] * apple_mult

            # In closure mode, sharply reduce apple importance
            if mode == "closure":
                apple_score = apple_score * closure_apple_scale

            deny_bonus = 0
            if opp_style == "greedy_like" and commit_rate > 0.4 and c.get("denies_enemy_apple", False):
                deny_bonus = 200

            # space control (apply area_boost)
            space_score = c["area"] * (10 * area_boost) + c["own_free"] * (8 * area_boost)

            total = kill_score * (6 if opp_style == "greedy_like" else 5) + apple_score + space_score
            total += deny_bonus

            # bounded pressure bonus (cannot dominate): each removed reply gives small bonus, capped
            if mode == "closure":
                # sharply reduce the value of forcing replies when already winning
                pressure_bonus = min(20, c.get("opp_pressure", 0) * 5)
            else:
                pressure_bonus = min(80, c.get("opp_pressure", 0) * 25)
            total += pressure_bonus

            # small finisher bonus when opponent left with <=1 replies and our area is safe
            if c.get("opp_finisher", False):
                total += 120

            # penalize adjacency risk stronger for random-like opponents
            if c["is_enemy_adjacent"] or c["is_enemy_near"]:
                total -= adjacency_penalty

            # --- New: corridor / tunnel awareness ---
            # Compute a shallow corridor depth: how many consecutive cells with <=1 exit this move leads into
            corridor_depth = self._corridor_depth(start=c["next_pos"], grid=grid,
                                                  blocked_extra={enemy_head} if enemy_next is None else {enemy_head, enemy_next},
                                                  max_depth=6)

            # Penalize moves that create or lead into deep narrow chains when in closure mode
            if mode == "closure":
                # heavy penalty for immediate one-exit moves
                if c["own_free"] <= 1:
                    total -= closure_ownfree_penalty
                # penalty scaled by corridor depth
                if corridor_depth >= closure_corridor_threshold:
                    total -= closure_corridor_penalty * corridor_depth
                # small penalty for low area
                if c["area"] < closure_area_min:
                    total -= 300

            scored.append((total, c))

        scored.sort(key=lambda x: x[0], reverse=True)

        # chaos: small nondeterminism among near-top
        top_score = scored[0][0]
        near_top = [s for s in scored if top_score - s[0] < 1.0]
        pick = scored[0]
        if len(near_top) > 1 and __import__("numpy").random.rand() < 0.15:
            import numpy as _np
            pick = near_top[_np.random.randint(len(near_top))]

        chosen = pick[1]["action"]
        self.last_direction = chosen
        return chosen

    # -------------------------
    # Helper methods
    # -------------------------

    def _next_pos(self, pos: Tuple[int, int], action: int) -> Tuple[int, int]:
        x, y = pos
        dx, dy = DIRECTION_VECTORS[action]
        return (x + dx) % GRID_SIZE, (y + dy) % GRID_SIZE

    def _toroidal_dist(self, a: Tuple[int, int], b: Tuple[int, int]) -> int:
        dx = abs(a[0] - b[0])
        dy = abs(a[1] - b[1])
        dx = min(dx, GRID_SIZE - dx)
        dy = min(dy, GRID_SIZE - dy)
        return dx + dy

    def _count_free_neighbors(
        self,
        pos: Tuple[int, int],
        grid,
        blocked_extra: Optional[Set[Tuple[int, int]]] = None,
    ) -> int:
        if blocked_extra is None:
            blocked_extra = set()

        count = 0
        for action in (UP, RIGHT, DOWN, LEFT):
            nx, ny = self._next_pos(pos, action)
            if (nx, ny) in blocked_extra:
                continue
            cell = grid[ny, nx]
            if cell != 2 and cell != 4:
                count += 1
        return count

    def _flood_fill_area(
        self,
        start: Tuple[int, int],
        grid,
        blocked_extra: Optional[Set[Tuple[int, int]]] = None,
    ) -> int:
        if blocked_extra is None:
            blocked_extra = set()

        sx, sy = start
        start_cell = grid[sy, sx]
        if start in blocked_extra or start_cell == 2 or start_cell == 4:
            return 0

        visited = set()
        q = deque([start])
        visited.add(start)

        area = 0
        while q:
            x, y = q.popleft()
            area += 1

            for action in (UP, RIGHT, DOWN, LEFT):
                nx, ny = self._next_pos((x, y), action)
                if (nx, ny) in visited:
                    continue
                if (nx, ny) in blocked_extra:
                    continue

                cell = grid[ny, nx]
                if cell == 2 or cell == 4:
                    continue

                visited.add((nx, ny))
                q.append((nx, ny))

        return area

    def _predict_greedy_enemy_move(self, observation: dict) -> Optional[Tuple[int, int]]:
        """
        Approximate the greedy enemy's next cell.

        We infer enemy direction from its neck if possible.
        Then simulate a greedy move:
        - no reverse
        - no moving into own body
        - choose action minimizing distance to nearest apple
        """
        grid = observation["grid"]
        enemy_head = observation["enemy_head"]
        apples = observation["apples"]

        if not apples:
            return None

        enemy_last_direction = self._infer_enemy_direction(grid, enemy_head)

        nearest_apple = min(apples, key=lambda a: self._toroidal_dist(enemy_head, a))

        best_action = None
        best_dist = float("inf")

        for action in (UP, RIGHT, DOWN, LEFT):
            if enemy_last_direction is not None and action == OPPOSITES.get(enemy_last_direction):
                continue

            nx, ny = self._next_pos(enemy_head, action)
            cell = grid[ny, nx]

            # Greedy agent avoids only its own body (enemy body from our perspective is 4)
            if cell == 4:
                continue

            dist = self._toroidal_dist((nx, ny), nearest_apple)
            if dist < best_dist:
                best_dist = dist
                best_action = action

        if best_action is None:
            return None

        return self._next_pos(enemy_head, best_action)

    def _infer_enemy_direction(self, grid, enemy_head: Tuple[int, int]) -> Optional[int]:
        """
        Infer enemy current direction using the body segment adjacent to the head.
        Enemy body is value 4 from our perspective.
        """
        hx, hy = enemy_head

        possible_necks = []
        for action in (UP, RIGHT, DOWN, LEFT):
            nx, ny = self._next_pos((hx, hy), action)
            if grid[ny, nx] == 4:
                possible_necks.append((nx, ny))

        if len(possible_necks) != 1:
            return None

        neck_x, neck_y = possible_necks[0]

        dx = (hx - neck_x) % GRID_SIZE
        dy = (hy - neck_y) % GRID_SIZE

        if dx == 1 and dy == 0:
            return RIGHT
        if dx == GRID_SIZE - 1 and dy == 0:
            return LEFT
        if dx == 0 and dy == 1:
            return DOWN
        if dx == 0 and dy == GRID_SIZE - 1:
            return UP

        return None

    def _corridor_depth(self, start: Tuple[int, int], grid, blocked_extra: Optional[Set[Tuple[int, int]]] = None, max_depth: int = 6) -> int:
        """Estimate shallow corridor/tunnel depth starting from `start`.

        Walk forward up to `max_depth` following single-exit cells (<=1 free neighbor)
        and return how many steps lead into such a narrow chain. This is a cheap,
        local heuristic to detect tunnels without deep search.
        """
        if blocked_extra is None:
            blocked_extra = set()

        # If starting cell is blocked or occupied, no corridor
        sx, sy = start
        start_cell = grid[sy, sx]
        if start in blocked_extra or start_cell == 2 or start_cell == 4:
            return 0

        visited = set([start])
        depth = 0
        pos = start

        while depth < max_depth:
            # gather free neighbors from current position (excluding visited and blocked)
            free_neighbors = []
            for action in (UP, RIGHT, DOWN, LEFT):
                nx, ny = self._next_pos(pos, action)
                if (nx, ny) in visited or (nx, ny) in blocked_extra:
                    continue
                cell = grid[ny, nx]
                if cell == 2 or cell == 4:
                    continue
                free_neighbors.append((nx, ny))

            # stop if branching or dead-end
            if len(free_neighbors) != 1:
                break

            # move into the single free neighbor and continue
            pos = free_neighbors[0]
            visited.add(pos)
            depth += 1

        return depth