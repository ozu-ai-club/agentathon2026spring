"""The Ultimate Hybrid Agent: Combining Iterative Deepening, Voronoi, Path Caching, Compute Memoization, Lock Breaking, and Apple Abandonment."""

import time
import numpy as np
from collections import deque

from src.agent import SnakeAgent
from src.game import UP, RIGHT, DOWN, LEFT, DIRECTION_VECTORS, GRID_SIZE, OPPOSITES


class GreedyAgent(SnakeAgent):
    def __init__(self, player_id: int) -> None:
        super().__init__(player_id)
        self.last_direction = RIGHT if player_id == 1 else LEFT
        self.move_count = 0
        self.last_moves = []
        self.enemy_move_history = []
        self.my_length = 3
        self.enemy_length = 3
        
        # Кэширование пути
        self.current_path = []
        self.path_index = 0
        
        # Кэш вычислений за один тик (для ускорения)
        self.turn_cache = {}
        
        # Детектор параллельного залипания
        self.parallel_lock_count = 0

    def get_action(self, observation: dict) -> int:
        start_time = time.time()
        
        # Очищаем кэш каждый новый ход
        self.turn_cache.clear()
        
        head = observation["my_head"]
        enemy_head = observation.get("enemy_head")
        grid = observation["grid"]
        apples = observation["apples"]
        
        self.move_count += 1
        self._update_lengths(grid)
        
        enemy_dir = self._infer_enemy_direction(enemy_head, grid)
        enemy_dist = self._toroidal_dist(head, enemy_head) if enemy_head else 1e9
        
        if enemy_dir is not None:
            self.enemy_move_history.append(enemy_dir)
            if len(self.enemy_move_history) > 5:
                self.enemy_move_history.pop(0)

        # === ДЕТЕКТОР ЗАЛИПАНИЯ (PARALLEL LOCK) ===
        if enemy_dir is not None and self.last_direction == enemy_dir and enemy_dist <= 2:
            self.parallel_lock_count += 1
        else:
            self.parallel_lock_count = 0
            
        length_ratio = self.my_length / max(self.enemy_length, 1)
        dynamic_weights = self._calculate_dynamic_weights(length_ratio, apples, head, enemy_head, grid)

        # === РАЗРЫВ ЗАЛИПАНИЯ ===
        if self.parallel_lock_count >= 3:
            dynamic_weights["aggression"] = -2.0  # Избегаем врага
            dynamic_weights["interception"] = 0.0 # Не пытаемся перехватить
            dynamic_weights["apple"] *= 5.0       # Яблоко становится главным приоритетом
            dynamic_weights["territory"] *= 1.5   # Ищем открытое пространство

        best_apple = self._select_best_apple(apples, head, enemy_head, grid, enemy_dist) if apples else None
        base_apple_dist = self._get_bfs_distance(head, best_apple, grid) if best_apple else 1e9

        # Использование кэшированного пути
        if best_apple and (not self.current_path or self.current_path[-1] != best_apple or self.path_index >= len(self.current_path)):
            self.current_path = self._get_bfs_path(head, best_apple, grid)
            self.path_index = 0
        elif not best_apple:
            self.current_path = []
            self.path_index = 0

        # --- ЭТАП 1: БАЗОВЫЕ ОЦЕНКИ (С КЭШИРОВАНИЕМ И ВОРОНЫМ) ---
        safe_moves = []
        
        for action in [UP, RIGHT, DOWN, LEFT]:
            if action == OPPOSITES.get(self.last_direction):
                continue

            nx, ny = self._simulate(head, action)

            if not self._is_safe(grid, nx, ny):
                continue

            if best_apple and not self._has_escape_route((nx, ny), grid, best_apple):
                continue

            g2 = grid.copy()
            g2[ny, nx] = 2

            score = 0

            # Бонус за следование просчитанному маршруту
            if self.current_path and self.path_index < len(self.current_path) - 1:
                next_path_pos = self.current_path[self.path_index + 1]
                if (nx, ny) == next_path_pos:
                    enemy_possible_moves = self._enemy_moves(enemy_head, grid) if enemy_head else []
                    if (nx, ny) not in enemy_possible_moves:
                        score += 200

            # Яблоки
            if best_apple:
                next_apple_dist = self._get_bfs_distance((nx, ny), best_apple, g2)
                if next_apple_dist == 1e9:
                    score -= 10000
                else:
                    apple_score = 500 - next_apple_dist * 20
                    if next_apple_dist <= 2: apple_score += 200
                    score += apple_score * dynamic_weights["apple"]

                    delta = base_apple_dist - next_apple_dist
                    if delta > 0: score += 150
                    elif delta < 0: score -= 50

            # Территория: Истинный Вороной с анализом тоннелей
            territory = self._voronoi_territory(g2, (nx, ny), enemy_head)
            score += territory * 3.0 * dynamic_weights["territory"]

            # Давление на врага
            if enemy_head:
                enemy_dist_next = self._toroidal_dist((nx, ny), enemy_head)
                if enemy_dist < 15 or (best_apple and self._toroidal_dist(head, best_apple) > 10):
                    score += (15 - enemy_dist_next) * dynamic_weights["aggression"]
                else:
                    score += (10 - enemy_dist_next) * dynamic_weights["aggression"] * 0.5

                if enemy_dist_next <= 1:
                    score += 25 * dynamic_weights["aggression"]

                if (nx, ny) == enemy_head:
                    if (self.enemy_length - self.my_length) >= 7: score += 500
                    else: score -= 5000
                        
                for ex, ey in self._enemy_moves(enemy_head, grid):
                    if (nx, ny) == (ex, ey):
                        if (self.enemy_length - self.my_length) >= 7: score += 150
                        else: score -= 2000

            # Штрафы за трение об тела и угрозу заворота
            adjacent_bodies = sum(1 for d in [UP, RIGHT, DOWN, LEFT]
                                  if grid[(ny + DIRECTION_VECTORS[d][1]) % GRID_SIZE,
                                          (nx + DIRECTION_VECTORS[d][0]) % GRID_SIZE] in (2, 4))
            score -= adjacent_bodies * 5
            score -= self._check_wraparound_threat((nx, ny), action, grid)

            head_flex = self._count_valid_moves((nx, ny), grid)
            if head_flex >= 3: score += 10

            safe_moves.append({'action': action, 'nx': nx, 'ny': ny, 'base_score': score, 'g2': g2})

        # --- ЭТАП 2: ЭКСТРЕННОЕ ВЫЖИВАНИЕ (ПОГОНЯ ЗА ХВОСТОМ) ---
        if not safe_moves:
            best_em_action = self.last_direction
            best_em_score = -1
            for action in [UP, RIGHT, DOWN, LEFT]:
                if action == OPPOSITES.get(self.last_direction): continue
                nx, ny = self._simulate(head, action)
                if grid[ny, nx] in [2, 4]:
                    free_space = self._count_valid_moves((nx, ny), grid)
                    if free_space > best_em_score:
                        best_em_score = free_space
                        best_em_action = action
            self.last_direction = best_em_action
            return self.last_direction

        # --- ЭТАП 3: ITERATIVE DEEPENING MINIMAX (ТАЙМ-МЕНЕДЖМЕНТ) ---
        safe_moves.sort(key=lambda x: x['base_score'], reverse=True)
        best_action = safe_moves[0]['action']
        
        for depth in range(1, 10):
            depth_best_score = -1e9
            depth_best_action = best_action
            timeout = False
            
            for move in safe_moves:
                # Оставляем запас времени (150 мс из 200 мс)
                if time.time() - start_time > 0.15:
                    timeout = True
                    break
                    
                mm_score = self._minimax_alphabeta(move['g2'], (move['nx'], move['ny']), enemy_head, depth=depth, alpha=-1e9, beta=1e9, maximizing=False)
                total_score = move['base_score'] + mm_score * dynamic_weights["minimax"]
                
                if total_score > depth_best_score:
                    depth_best_score = total_score
                    depth_best_action = move['action']
                    
            if timeout:
                break
                
            best_action = depth_best_action
            if len(safe_moves) == 1:
                break

        self.last_direction = best_action
        self.last_moves.append(self.last_direction)
        if len(self.last_moves) > 4:
            self.last_moves.pop(0)

        # Обновление индекса пути
        if self.current_path and self.path_index < len(self.current_path) - 1:
            next_pos = self.current_path[self.path_index + 1]
            if (self._simulate(head, self.last_direction)) == next_pos:
                self.path_index += 1
            else:
                self.current_path = []
                self.path_index = 0
                
        # Проверка безопасности следующего шага в маршруте
        if self.current_path and self.path_index < len(self.current_path) - 1:
            next_pos = self.current_path[self.path_index + 1]
            if not self._is_safe(grid, next_pos[0], next_pos[1]):
                self.current_path = []
                self.path_index = 0

        return self.last_direction

    def _simulate(self, pos, action):
        dx, dy = DIRECTION_VECTORS[action]
        return ((pos[0] + dx) % GRID_SIZE, (pos[1] + dy) % GRID_SIZE)

    def _is_safe(self, g, x, y):
        return g[y, x] not in [1, 2, 3, 4]

    def _toroidal_dist(self, a, b):
        dx = min(abs(a[0] - b[0]), GRID_SIZE - abs(a[0] - b[0]))
        dy = min(abs(a[1] - b[1]), GRID_SIZE - abs(a[1] - b[1]))
        return dx + dy

    def _get_bfs_distance(self, start, target, grid):
        if target is None: return 1e9
        cache_key = ("bfs", start, target)
        if cache_key in self.turn_cache:
            return self.turn_cache[cache_key]

        q = deque([(start, 0)])
        visited = {start}
        while q:
            (cx, cy), dist = q.popleft()
            if (cx, cy) == target:
                self.turn_cache[cache_key] = dist
                return dist
            for d in [UP, RIGHT, DOWN, LEFT]:
                nx, ny = self._simulate((cx, cy), d)
                if (nx, ny) not in visited and grid[ny, nx] in [0, 5]:
                    visited.add((nx, ny))
                    q.append(((nx, ny), dist + 1))
                    
        self.turn_cache[cache_key] = 1e9
        return 1e9

    def _get_bfs_path(self, start, target, grid):
        if target is None: return []
        q = deque([(start, [])])
        visited = {start}
        while q:
            (cx, cy), path = q.popleft()
            if (cx, cy) == target: return path + [(cx, cy)]
            for d in [UP, RIGHT, DOWN, LEFT]:
                nx, ny = self._simulate((cx, cy), d)
                if (nx, ny) not in visited and grid[ny, nx] in [0, 5]:
                    visited.add((nx, ny))
                    q.append(((nx, ny), path + [(cx, cy)]))
        return []

    def _voronoi_territory(self, g, my_pos, enemy_pos):
        if not enemy_pos: return 1000.0
            
        q = deque()
        q.append((my_pos, 1, 0))
        q.append((enemy_pos, 2, 0))
        
        visited = {my_pos: 1, enemy_pos: 2}
        my_score = 0.0
        enemy_score = 0.0
        
        iters = 0
        while q and iters < 800:
            curr_pos, owner, dist = q.popleft()
            iters += 1
            
            free_neighbors = 0
            for d in [UP, RIGHT, DOWN, LEFT]:
                nx, ny = self._simulate(curr_pos, d)
                if g[ny, nx] in [0, 5]:
                    free_neighbors += 1
            
            cell_value = 1.0
            if free_neighbors <= 2:
                cell_value = 0.3
                
            if owner == 1: my_score += cell_value
            else: enemy_score += cell_value
                
            for d in [UP, RIGHT, DOWN, LEFT]:
                nx, ny = self._simulate(curr_pos, d)
                if (nx, ny) not in visited and g[ny, nx] in [0, 5]:
                    visited[(nx, ny)] = owner
                    q.append(((nx, ny), owner, dist + 1))
                    
        return my_score - enemy_score

    def _enemy_moves(self, pos, g):
        moves = []
        if not pos: return moves
        for d in [UP, RIGHT, DOWN, LEFT]:
            nx, ny = self._simulate(pos, d)
            if self._is_safe(g, nx, ny): moves.append((nx, ny))
        return moves

    def _minimax_alphabeta(self, g, my_pos, enemy_pos, depth, alpha, beta, maximizing):
        if depth == 0:
            my_flex = self._count_valid_moves(my_pos, g)
            enemy_flex = self._count_valid_moves(enemy_pos, g) if enemy_pos else 0
            return (my_flex - enemy_flex) * 10

        if maximizing:
            value = -1e9
            for d in [UP, RIGHT, DOWN, LEFT]:
                nx, ny = self._simulate(my_pos, d)
                if not self._is_safe(g, nx, ny): continue
                g2 = g.copy()
                g2[ny, nx] = 2
                score = self._minimax_alphabeta(g2, (nx, ny), enemy_pos, depth - 1, alpha, beta, False)
                value = max(value, score)
                alpha = max(alpha, value)
                if beta <= alpha: break
            return value if value != -1e9 else -1000
        else:
            value = 1e9
            if not enemy_pos: return 0
            for ex, ey in self._enemy_moves(enemy_pos, g):
                g2 = g.copy()
                g2[ey, ex] = 4
                score = self._minimax_alphabeta(g2, my_pos, (ex, ey), depth - 1, alpha, beta, True)
                value = min(value, score)
                beta = min(beta, value)
                if beta <= alpha: break
            return value if value != 1e9 else 1000

    def _update_lengths(self, grid):
        my_count = np.count_nonzero(grid == 2) + 1
        enemy_count = np.count_nonzero(grid == 4) + 1
        self.my_length = max(my_count, 3)
        self.enemy_length = max(enemy_count, 3)

    def _calculate_dynamic_weights(self, length_ratio, apples, my_head, enemy_head, grid):
        weights = {"apple": 2.0, "territory": 1.0, "minimax": 0.5, "aggression": 1.0, "interception": 1.0}
        if self.move_count < 150:
            weights["apple"] = 3.0
            weights["territory"] = 0.5
        elif self.move_count > 800 and length_ratio <= 1.0:
            weights["apple"] = 5.0
            weights["territory"] = 0.2
            weights["aggression"] = 0.0
        if length_ratio < 0.9:
            weights["apple"] *= 2.0
            weights["territory"] *= 0.7
        if (self.enemy_length - self.my_length) >= 7:
            weights["aggression"] *= 2.5
            weights["interception"] *= 2.0
            weights["territory"] *= 0.5
            weights["apple"] *= 0.5
        return weights

    def _select_best_apple(self, apples, my_head, enemy_head, grid, enemy_dist):
        if not apples: return None
        best_apple = None
        best_score = -1e9
        
        fallback_apple = None
        fallback_score = -1e9
        
        for apple in apples:
            apple_dist = self._get_bfs_distance(my_head, apple, grid)
            if apple_dist == 1e9: continue
            
            enemy_to_apple = self._get_bfs_distance(enemy_head, apple, grid) if enemy_head else 1e9
            
            score = 1000 - apple_dist * 20
            
            # Сохраняем лучший вариант на случай, если ВСЕ яблоки ближе к врагу
            if score > fallback_score:
                fallback_score = score
                fallback_apple = apple

            # === АНАЛИЗАТОР "УПУЩЕННОГО ЯБЛОКА" ===
            # Если враг на 100% ближе к этому яблоку по реальному пути (BFS), 
            # мы не будем тратить ходы, плетясь за ним. Игнорируем это яблоко.
            if enemy_head and enemy_to_apple < apple_dist:
                continue
            # ========================================
            
            if enemy_to_apple > apple_dist + 2: score += 300
            if self._is_dangerous_apple(apple, grid): score -= 500
            score += self._territory_expansion_bonus(apple, my_head, grid) * 5
            
            if score > best_score:
                best_score = score
                best_apple = apple
                
        # Если все яблоки оказались ближе к врагу:
        if best_apple is None:
            # Если мы отстаем по размеру, берем fallback (рискуем)
            if self.enemy_length > self.my_length:
                return fallback_apple
            # Если мы ведем в счете или равны — возвращаем None. 
            # Змея забудет про яблоки и займет идеальную позицию (Вороной) для следующего спавна!
            return None
            
        return best_apple

    def _is_dangerous_apple(self, apple, grid):
        visited = set()
        q = deque([apple])
        count = 0
        while q and count < 20:
            x, y = q.popleft()
            if (x, y) in visited: continue
            visited.add((x, y))
            count += 1
            for d in [UP, RIGHT, DOWN, LEFT]:
                nx, ny = self._simulate((x, y), d)
                if (nx, ny) not in visited and grid[ny, nx] not in [1, 2, 3, 4]:
                    q.append((nx, ny))
        return count < 5

    def _territory_expansion_bonus(self, apple, my_head, grid):
        directions_to_apple = []
        dx = (apple[0] - my_head[0] + GRID_SIZE) % GRID_SIZE
        dy = (apple[1] - my_head[1] + GRID_SIZE) % GRID_SIZE
        if 0 < dx <= GRID_SIZE // 2: directions_to_apple.append("right")
        elif dx > GRID_SIZE // 2: directions_to_apple.append("left")
        if 0 < dy <= GRID_SIZE // 2: directions_to_apple.append("down")
        elif dy > GRID_SIZE // 2: directions_to_apple.append("up")
        return 15 if directions_to_apple else 0

    def _has_escape_route(self, pos, grid, target_apple):
        visited = set()
        q = deque([pos])
        count = 0
        while q and count < 15:
            x, y = q.popleft()
            if (x, y) in visited: continue
            visited.add((x, y))
            count += 1
            if (x, y) == target_apple: return True
            for d in [UP, RIGHT, DOWN, LEFT]:
                nx, ny = self._simulate((x, y), d)
                if (nx, ny) not in visited and grid[ny, nx] in [0, 5]:
                    q.append((nx, ny))
        return count >= 10

    def _predict_enemy_direction(self):
        if not self.enemy_move_history: return None
        if len(self.enemy_move_history) < 2: return self.enemy_move_history[-1]
        from collections import Counter
        return Counter(self.enemy_move_history[-3:]).most_common(1)[0][0]

    def _count_valid_moves(self, pos, grid):
        count = 0
        for d in [UP, RIGHT, DOWN, LEFT]:
            nx, ny = self._simulate(pos, d)
            if self._is_safe(grid, nx, ny): count += 1
        return count

    def _infer_enemy_direction(self, enemy_head, grid):
        if not enemy_head: return None
        for action in [UP, RIGHT, DOWN, LEFT]:
            dx, dy = DIRECTION_VECTORS[action]
            px = (enemy_head[0] + dx) % GRID_SIZE
            py = (enemy_head[1] + dy) % GRID_SIZE
            if grid[py, px] == 4: return OPPOSITES[action]
        return None

    def _check_wraparound_threat(self, pos, action, grid):
        threat_score = 0
        dx, dy = DIRECTION_VECTORS[action]
        for step in range(1, 3):
            cell = grid[(pos[1] + dy * step) % GRID_SIZE, (pos[0] + dx * step) % GRID_SIZE]
            if cell == 3: threat_score += 20
            elif cell == 4: threat_score += 10
        return threat_score