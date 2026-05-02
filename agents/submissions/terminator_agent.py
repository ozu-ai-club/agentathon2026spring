import time
from collections import deque
from src.agent import SnakeAgent

class TerminatorAgent(SnakeAgent):
    """
    TerminatorAgent v3: The Ultimate Competitor.
    - Corrected indexing (numpy grid is [y, x]).
    - Implements Toroidal Manhattan + Flood Fill limits.
    """
    def __init__(self, player_id: int) -> None:
        super().__init__(player_id)
        self.grid_size = 50
        self.directions = [
            (0, (0, -1)),  # UP
            (1, (1, 0)),   # RIGHT
            (2, (0, 1)),   # DOWN
            (3, (-1, 0)),  # LEFT
        ]

    def get_action(self, observation: dict) -> int:
        grid = observation["grid"]
        my_head = tuple(observation["my_head"])
        my_len = observation["my_length"]
        enemy_head = tuple(observation["enemy_head"])
        apples = [tuple(a) for a in observation["apples"]]
        
        valid_moves = []
        for d_idx, (dx, dy) in self.directions:
            nx = (my_head[0] + dx) % self.grid_size
            ny = (my_head[1] + dy) % self.grid_size
            if grid[ny, nx] in (0, 5, 3):
                valid_moves.append((d_idx, nx, ny))
                
        if not valid_moves:
            # Go straight (default) if completely trapped to avoid exceptions
            return 0
            
        enemy_next = set()
        for _, (dx, dy) in self.directions:
            nx = (enemy_head[0] + dx) % self.grid_size
            ny = (enemy_head[1] + dy) % self.grid_size
            enemy_next.add((nx, ny))
            
        def get_space(startX, startY):
            visited = {(startX, startY)}
            q = deque([(startX, startY)])
            space = 0
            limit = my_len + 75
            
            while q and space < limit:
                cx, cy = q.popleft()
                space += 1
                for _, (dx, dy) in self.directions:
                    nx, ny = (cx + dx) % self.grid_size, (cy + dy) % self.grid_size
                    if (nx, ny) not in visited and grid[ny, nx] in (0, 5):
                        visited.add((nx, ny))
                        q.append((nx, ny))
            return space

        def get_manhattan(x1, y1, x2, y2):
            dx = abs(x1 - x2)
            dy = abs(y1 - y2)
            return min(dx, self.grid_size - dx) + min(dy, self.grid_size - dy)

        move_scores = []
        for d_idx, nx, ny in valid_moves:
            is_their_head_now = (grid[ny, nx] == 3)
            is_risk = (nx, ny) in enemy_next
            
            space = 0 if is_their_head_now else get_space(nx, ny)
            capped_space = min(space, my_len)
            
            dist = 9999
            if apples:
                dist = min([get_manhattan(nx, ny, ax, ay) for ax, ay in apples])
                
            score_tuple = (
                not is_their_head_now,      
                capped_space,               
                not is_risk,                
                space,                      
                -dist                       
            )
            move_scores.append((score_tuple, d_idx))
            
        if move_scores:
            move_scores.sort(reverse=True)
            return move_scores[0][1]
            
        return 0
