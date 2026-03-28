import numpy as np
from collections import deque
from src.agent import SnakeAgent
from src.game import UP, RIGHT, DOWN, LEFT, DIRECTION_VECTORS, GRID_SIZE, OPPOSITES

class MyAgentB(SnakeAgent):
    def __init__(self, player_id: int) -> None:
        super().__init__(player_id)
        # Başlangıç yönü (Oyuncu 1 sağa, Oyuncu 2 sola başlar)
        self.last_direction = RIGHT if player_id == 1 else LEFT

    def get_action(self, observation: dict) -> int:
        # --- 1. VERİLERİ TOPLA ---
        my_head = observation["my_head"]       # Kafamın koordinatı (x, y)
        grid = observation["grid"]             # Harita matrisi (0:Boş, 5:Elma, 2:Ben, 4:Rakip)
        apples = observation["apples"]         # Elmaların listesi
        my_len = observation["my_length"]       # Mevcut boyum
        enemy_head = observation["enemy_head"] # Rakip kafa koordinatı
        enemy_len = observation["enemy_length"] # Rakip boyu
        
        # En güvenli yer olan kendi kuyruğumuzu buluyoruz (Sıkışınca oraya gideceğiz)
        my_tail = self._find_tail(grid, self.player_id)

        # Rakiple aramdaki toroidal (Pacman tipi) mesafe
        dist_to_enemy = self._toroidal_dist(my_head, enemy_head)

        # --- 2. STRATEJİK MOD SEÇİMİ (SENİN 3'LÜ MANTIĞIN) ---
        mode = "GELISIM" # Varsayılan: Elma ye ve büyü
        
        # Eğer rakip yakınsa ve bizden kısaysa: SALDIRIYA GEÇ
        if my_len > enemy_len + 2 and dist_to_enemy < 12:
            mode = "AGRESIF"
        # Eğer rakip yakınsa ve bizden uzunsa: KAÇ (HAYATTA KAL)
        elif my_len <= enemy_len and dist_to_enemy < 10:
            mode = "BARISCIL"

        # Çarpışmayacağımız (intihar olmayan) yönleri listele
        valid_moves = self._get_valid_moves(my_head, grid, my_len, enemy_len)
        
        # Gidecek yer yoksa eski yönde devam et (Zaten öleceğiz ama pes etme)
        if not valid_moves: return self.last_direction

        # Rakibin bir sonraki adımda ulaşabileceği tehlikeli kareler
        enemy_threat_cells = self._get_adjacent_cells(enemy_head)
        
        best_action = valid_moves[0]
        best_score = -float('inf')

        # --- 3. HAMLELERİ PUANLA ---
        for action in valid_moves:
            nx, ny = self._get_next_cell(my_head, action)
            score = 0

            # --- A. HAYATTA KALMA ANALİZİ (FLOOD FILL) ---
            # Gideceğimiz yönde kaç karelik boş alan var? (250 kareye kadar bak)
            space = self._flood_fill(nx, ny, grid, limit=250)
            
            # Ana Puan: Ne kadar çok boş alan varsa o kadar iyi
            score += space * 15 
            
            # KRİTİK: Eğer boş alan boyumuzdan küçükse, orası bir çıkmaz sokaktır!
            if space < my_len + 2:
                score -= 500000 # Çok ağır ceza

            # KRİTİK: Rakip bizden büyükse kafa kafaya gelme (Kamikaze koruması)
            if my_len <= enemy_len and (nx, ny) in enemy_threat_cells:
                score -= 200000

            # --- B. TÜNEL VE DAR ALAN KONTROLÜ ---
            obs_count = self._count_obstacles((nx, ny), grid)
            if obs_count >= 2: # Sağımız solumuz kapalıysa tünele giriyoruz demektir
                score -= 10000 * obs_count

            # --- C. MODA GÖRE HEDEF SEÇİMİ ---
            dist_to_e = self._toroidal_dist((nx, ny), enemy_head)

            if mode == "GELISIM":
                if apples:
                    # Elmaya olan mesafeyi puanla (Mesafe arttıkça puan düşer)
                    dists = [self._toroidal_dist((nx, ny), a) for a in apples]
                    score -= min(dists) * 50
                # Elma yoksa kendi kuyruğunu takip ederek güvenli bölgede kal
                score -= self._toroidal_dist((nx, ny), my_tail) * 5

            elif mode == "AGRESIF":
                # Rakibe yaklaşmayı (darlamayı) yüksek puanla ödüllendir
                score -= dist_to_e * 150
                if apples: # Elma da önemli ama öncelik darlamak
                    score -= min([self._toroidal_dist((nx, ny), a) for a in apples]) * 10

            elif mode == "BARISCIL":
                # Rakipten uzaklaşmayı ödüllendir ve kuyruğuna (en güvenli yere) sığın
                score += dist_to_e * 100
                score -= self._toroidal_dist((nx, ny), my_tail) * 60

            # En yüksek puanlı hamleyi seçiyoruz
            if score > best_score:
                best_score = score
                best_action = action

        self.last_direction = best_action
        return best_action

    # --- YARDIMCI ARAÇLAR (HESAPLAMA MOTORLARI) ---

    def _find_tail(self, grid, p_id):
        """Kendi gövdemizdeki en uzak noktayı (kuyruğu) bulur."""
        body_val = 2 if p_id == 1 else 4
        coords = np.argwhere(grid == body_val)
        if len(coords) > 0:
            return (coords[-1][1], coords[-1][0])
        return (0,0)

    def _count_obstacles(self, cell, grid):
        """Hücrenin etrafındaki engel sayısını (0-4) döner."""
        count = 0
        for nx, ny in self._get_adjacent_cells(cell):
            if grid[ny, nx] in (2, 4): # Duvar veya gövde varsa
                count += 1
        return count

    def _get_next_cell(self, cell, action):
        """Toroidal (harita sonu başı) koordinat hesaplar."""
        dx, dy = DIRECTION_VECTORS[action]
        return ((cell[0] + dx) % GRID_SIZE, (cell[1] + dy) % GRID_SIZE)

    def _get_adjacent_cells(self, cell):
        """Dört bir yandaki hücreleri listeler."""
        return [self._get_next_cell(cell, a) for a in [UP, RIGHT, DOWN, LEFT]]

    def _get_valid_moves(self, head, grid, my_len, en_len):
        """Sadece boş alanlara veya elmalara giden yönleri filtreler."""
        moves = []
        for a in [UP, RIGHT, DOWN, LEFT]:
            if a == OPPOSITES.get(self.last_direction): continue # Geriye dönmeyi engelle
            nx, ny = self._get_next_cell(head, a)
            # 0: Boş, 5: Elma (Gidilebilir alanlar)
            if grid[ny, nx] in (0, 5): moves.append(a)
        return moves

    def _flood_fill(self, sx, sy, grid, limit):
        """BFS kullanarak gidilebilecek toplam alanı hesaplar."""
        visited = set([(sx, sy)])
        queue = deque([(sx, sy)])
        count = 0
        while queue and count < limit:
            cx, cy = queue.popleft()
            count += 1
            for nx, ny in self._get_adjacent_cells((cx, cy)):
                if (nx, ny) not in visited and grid[ny, nx] in (0, 5):
                    visited.add((nx, ny))
                    queue.append((nx, ny))
        return count

    def _toroidal_dist(self, a, b):
        """Sonsuz (dönen) haritada iki nokta arası en kısa mesafe."""
        dx = min(abs(a[0] - b[0]), GRID_SIZE - abs(a[0] - b[0]))
        dy = min(abs(a[1] - b[1]), GRID_SIZE - abs(a[1] - b[1]))
        return dx + dy