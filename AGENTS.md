# Ajanlar / Agents

Tüm ajanlar `src/agent.py` dosyasında tanımlanan soyut `SnakeAgent` temel sınıfından miras alır.

All agents inherit from the abstract `SnakeAgent` base class defined in `src/agent.py`.

## Temel Sınıf: SnakeAgent / Base Class: SnakeAgent

```python
class SnakeAgent:
    def __init__(self, player_id: int) -> None
    def get_action(self, observation: dict) -> int
```

- `__init__` maç başlamadan önce bir kez çağrılır, süre sınırı yoktur. Model yükleme, ön hesaplama, arama tabloları vb. için kullanılır.
- `__init__` is called once before the match starts with no time limit. Use it for model loading, precomputation, lookup tables, etc.
- `get_action` her oyun adımında çağrılır ve **200ms içinde dönmelidir**. Zaman aşımı veya istisna durumunda yılan mevcut yönünde devam eder.
- `get_action` is called every game step and **must return within 200ms**. If it times out or raises an exception, the snake continues in its current direction.

### Gözlem Formatı / Observation Format

```python
{
    "grid": np.ndarray(50, 50),   # 0=boş/empty, 1=benim_kafam/my_head, 2=benim_gövdem/my_body,
                                   # 3=düşman_kafası/enemy_head, 4=düşman_gövdesi/enemy_body, 5=elma/apple
    "step": int,                   # Mevcut oyun adımı / Current game step (0-999)
    "my_head": (x, y),
    "my_length": int,
    "enemy_head": (x, y),
    "enemy_length": int,
    "apples": [(x, y), ...],       # Izgarada her zaman 3 elma / Always 3 apples on the grid
}
```

Izgara her zaman **sizin bakış açınızdan** verilir — siz her zaman `1`/`2`, rakip her zaman `3`/`4`'tür.

The grid is always from **your perspective** — you are always `1`/`2`, opponent is always `3`/`4`.

### Dönüş Değeri / Return Value

Seçilen yönü temsil eden bir tamsayı / An integer representing the chosen direction: `0=UP`, `1=RIGHT`, `2=DOWN`, `3=LEFT`.

---

## Ajan Özeti / Agent Overview

| Ajan / Agent | Dosya / File | Sınıf / Class | Karmaşıklık / Complexity |
|-------|------|-------|------------|
| [Random Agent](#random-agent) | `random_agent.py` | `RandomAgent` | Temel / Basic |
| [Greedy Agent](#greedy-agent) | `greedy_agent.py` | `GreedyAgent` | Temel / Basic |
| [Terminator Agent](#terminator-agent) | `terminator_agent.py` | `TerminatorAgent` | Orta / Intermediate |
| [Void (Ultimate Agent)](#void-ultimate-agent) | `void.py` | `UltimateAgent` | İleri / Advanced |
| [CanSnakes (Anti-Greedy)](#cansnakes-anti-greedy) | `cansnakesibelcan.py` | `MyAgent` | İleri / Advanced |
| [Edi Agent](#edi-agent) | `edi_agent.py` | `EdiAgent` | İleri / Advanced |
| [Tsuchinoko (Deny Agent)](#tsuchinoko-deny-agent) | `tsuchinoko.py` | `DenyAgent` | İleri / Advanced |
| [Makineciler (Exploit Agent)](#makineciler-exploit-agent) | `makineciler.py` | `ExploitAgent` | İleri / Advanced |
| [Pierdoon (Hybrid Agent)](#pierdoon-hybrid-agent) | `pierdoon.py` | `GreedyAgent` | İleri / Advanced |
| [ML Agent](#ml-agent) | `MLAgent.py` | `MLAgent1` | İleri / Advanced |
| [Kurtlar Vadisi Fırat](#kurtlar-vadisi-fırat) | `kurtlarvadisifirat.py` | `MyAgentB` | Orta / Intermediate |

---

## Random Agent

**Dosya / File:** `random_agent.py` | **Sınıf / Class:** `RandomAgent`

En basit temel ajan. Geri dönüşlerden ve kendi gövdesinden kaçınarak her adımda rastgele geçerli bir yön seçer. Alt sınır benchmarkı olarak kullanışlıdır.

The simplest baseline agent. Picks a random valid direction each step while avoiding reversals and its own body. Useful as a lower-bound benchmark.

**Mekanikler / Mechanics:**
- Ters yön ve kendi gövde hücrelerini filtreler / Filters out reverse direction and own body cells
- Kalan geçerli hamlelerden rastgele seçim yapar / Selects uniformly at random from remaining valid moves
- Tüm hamleler gövdeye gidiyorsa düz devam eder / Falls back to going straight if all moves lead to body

---

## Greedy Agent

**Dosya / File:** `greedy_agent.py` | **Sınıf / Class:** `GreedyAgent`

Her zaman en yakın elmayı kovalayan basit bir temel ajan. Rakipten kaçınma veya alan yönetimi yapmaz.

A simple baseline that always chases the nearest apple. Makes no attempt to avoid the opponent or manage space.

**Mekanikler / Mechanics:**
- Toroidal Manhattan mesafesiyle en yakın elmayı bulur / Finds the nearest apple by toroidal Manhattan distance
- Geri dönüş olmayan her yönü değerlendirir ve elmaya mesafeyi minimize edeni seçer / Evaluates each non-reverse direction and picks the one that minimizes distance to that apple
- Kendi gövdesinden kaçınır ama düşman pozisyonunu tamamen görmezden gelir / Avoids own body but ignores enemy position entirely

---

## Terminator Agent

**Dosya / File:** `terminator_agent.py` | **Sınıf / Class:** `TerminatorAgent`

Flood fill kullanarak elma takibi ile mekansal farkındalığı dengeleyen orta seviye bir ajan.

An intermediate-level agent that balances apple pursuit with spatial awareness using flood fill.

**Mekanikler / Mechanics:**
- Geçerli hamleleri filtreler (boş, elma veya düşman kafa hücreleri) / Filters valid moves (empty, apple, or enemy head cells)
- Her aday hamle için flood fill ile erişilebilir alanı hesaplar (`gövde_uzunluğu + 75` ile sınırlı) / Computes flood fill reachable area for each candidate move (capped at `body_length + 75`)
- Risk değerlendirmesi için düşmanın olası sonraki pozisyonlarını takip eder / Tracks enemy's possible next positions for risk assessment
- Tuple tabanlı öncelik sistemiyle hamleleri puanlar / Scores moves using a tuple-based priority system:
  1. Düşman kafasına doğrudan gitmeyi engelle / Avoid moving directly onto the enemy head
  2. Sınırlı erişilebilir alanı maksimize et (hayatta kalma) / Maximize capped reachable space (survival)
  3. Düşmanın sonraki hamlelerine komşu hücrelerden kaçın / Avoid cells adjacent to enemy's next moves
  4. Toplam erişilebilir alanı maksimize et / Maximize total reachable space
  5. En yakın elmaya mesafeyi minimize et / Minimize distance to nearest apple

---

## Void (Ultimate Agent)

**Dosya / File:** `void.py` | **Sınıf / Class:** `UltimateAgent`

A* yol bulma, flood fill ve düşmana yönelik sezgisel yöntemleri birleştiren üst düzey bir ajan.

A high-level agent combining A* pathfinding, flood fill, and adversarial heuristics.

**Strateji Yığını / Strategy Stack:**
1. **Güvenlik Filtresi / Safety Filter** — anlık ölümcül hamleleri eler / eliminates immediately lethal moves
2. **Flood Fill** — her aday için erişilebilir alanı değerlendirir (hayatta kalma kontrolü) / evaluates reachable area for each candidate (survival check)
3. **A\* Yol Bulma / A\* Pathfinding** — toroidal Manhattan mesafesini kabul edilebilir sezgisel olarak kullanarak en yakın elmaya optimal yol bulur / finds heuristic-guided optimal path to nearest apple using toroidal Manhattan distance as an admissible heuristic
4. **Düşmana Baskı / Adversarial Pressure** — düşmandan uzun olunca rakibin alanını sıkıştırmaya çalışır; her hamlenin düşmanın flood fill alanını ve A* elma yolunu nasıl etkilediğini simüle eder / when longer than enemy, actively tries to compress opponent's space; simulates how each move affects the enemy's flood fill area and A* apple path
5. **İleriye Bakma / Lookahead** — kafa kafaya çarpışmalardan kaçınmak için düşmanın olası sonraki pozisyonlarını tahmin eder / predicts enemy's next possible positions to avoid head-on collisions
6. **Yedek / Fallback** — tüm hamleler tehlikeliyse maksimum flood fill olanı seçer / if all moves are dangerous, picks the one with maximum flood fill

**Temel Kararlar / Key Decisions:**
- Düşmandan **uzun** olunca: rakibin elma yollarını agresif şekilde keser ve alanını sıkıştırır, A* rotasını tamamen kesmek için +150 bonus / When **longer** than enemy: aggressively cuts off opponent's apple paths and compresses their area, with a +150 bonus for completely blocking their A* route
- Düşmandan **kısa** olunca: elma mesafesi ve kendi flood fill'ine odaklanarak tamamen büyümeye yönelir / When **shorter**: focuses purely on growth by prioritizing apple distance and own flood fill
- **Son 100 adım**: uzunlukta öndeyse liderliği korumak için bonus uygular / **Last 100 steps**: if ahead in length, applies bonus to maintain the lead
- Kafa kafaya risk -500 ceza uygular; dar alanlar (<10 hücre) artan cezalar alır / Head-on risk applies a -500 penalty; tight spaces (<10 cells) get escalating penalties

---

## CanSnakes (Anti-Greedy)

**Dosya / File:** `cansnakesibelcan.py` | **Sınıf / Class:** `MyAgent`

Özellikle greedy tarzı rakiplere karşı tasarlanmış sofistike adaptif bir ajan. Histerezis ile rakip davranış tespiti ve birden fazla çalışma modu içerir.

A sophisticated adaptive agent designed specifically to counter greedy-style opponents. Features opponent behavior detection with hysteresis and multiple operating modes.

**Rakip Tespiti / Opponent Detection:**
- Her adımda boyun pozisyonundan düşman yönünü çıkarır / Infers enemy direction from neck position each tick
- Rakip stilini sınıflandırmak için son 6 hamlede yön kararlılığını izler / Tracks directional stability over last 6 moves to classify opponent style:
  - **greedy_like** — kararlı, tahmin edilebilir yön değişimleri (güven >= +3) / stable, predictable direction changes (confidence >= +3)
  - **random_like** — düzensiz hareket (güven <= -3) / erratic movement (confidence <= -3)
  - **neutral** — belirsiz / inconclusive
- Mod değişimini önlemek için güven histerezisi (-6 ile +6 arası) kullanır / Uses confidence hysteresis (-6 to +6) to prevent mode flipping
- Düşmanın elma taahhüt oranını izler (en yakın elmaya ne sıklıkla yaklaştığı) / Monitors enemy's apple commitment rate (how often they move closer to their nearest apple)

**Çalışma Modları / Operating Modes:**
- **Tempo** (greedy'ye karşı): agresif elma yarışması, kontrollü yakınlık izni, yüksek elma agresyonu (1.8x), greedy akışları cezalandırır / aggressive apple contesting, allows controlled adjacency, high apple aggression (1.8x), punishes greedy flows
- **Stability** (random'a karşı): savunmacı, riskten kaçınır, alanı tercih eder, daha geniş yakınlık kaçınma yarıçapı, azaltılmış elma önceliği / defensive, avoids risk, prefers space, wider adjacency avoidance radius, reduced apple priority
- **Closure** (kazanırken): liderliği korur, tünelleri/koridorları ağır cezalandırır, elma takibini minimize eder, mobiliteyi maksimize eder / protects lead, heavily penalizes tunnels/corridors, minimizes apple pursuit, maximizes mobility

**Temel Mekanikler / Key Mechanics:**
- Greedy düşmanın bir sonraki hamlesini elma kovalama mantığını simüle ederek tahmin eder / Predicts greedy enemy's next move by simulating their apple-chasing logic
- Erken oyun açılışı (adım 4-80): rakibin taahhüt ettiği elmaları yarışır, elma engelleme önceliği ile / Early-game opening (steps 4-80): contests apples the opponent is committed to, with apple denial priority
- Koridor/tünel tespiti: çıkmaz sokakları tespit etmek için tek çıkışlı zincirleri 6 derinliğe kadar yürür / Corridor/tunnel detection: walks single-exit chains up to depth 6 to avoid dead ends
- Baskınlık geçersiz kılma: bir hamle güvenli alana, iyi mobiliteye sahipse ve rakibi sıkıştırıyorsa hemen alır / Dominance override: when a move has safe space, good mobility, and leaves opponent cramped, takes it immediately
- Tahmin edilemezlik için neredeyse eşit üst hamleler arasında küçük rastgelelik (%15 şans) / Small nondeterminism (15% chance) among near-equal top moves to avoid predictability

---

## Edi Agent

**Dosya / File:** `edi_agent.py` | **Sınıf / Class:** `EdiAgent`

Puanlama parametreleri evrimsel optimizasyonla ayarlanabilen ağırlık odaklı sezgisel bir ajan. Optimize edilmiş flood fill performansı için numpy boolean dizileri kullanır.

A weight-driven heuristic agent whose scoring parameters can be tuned via evolutionary optimization. Uses numpy boolean arrays for optimized flood fill performance.

**Ağırlık Sistemi / Weight System:**
- Alan puanlama, elma çekiciliği, düşman cezaları ve faz bonuslarını kontrol eden 17 yapılandırılabilir ağırlık / 17 configurable weights controlling area scoring, apple attraction, enemy penalties, and phase bonuses
- Mevcutsa `edi_weights.npy`'den ağırlıkları yükler; yoksa sabit kodlu varsayılanları kullanır / Loads weights from `edi_weights.npy` if present; otherwise uses hardcoded defaults
- Harici olarak `train_edi.py` ile eğitilmek üzere tasarlanmıştır (evrimsel parametre araması) / Designed to be trained externally with `train_edi.py` (evolutionary parameter search)

**Puanlama Bileşenleri / Scoring Components:**
- **Alan tuzakları / Area traps**: eşiklerin altındaki flood fill alanları için artan cezalar (5, 10, yarı uzunluk, tam uzunluk) / escalating penalties for flood fill areas below thresholds (5, 10, half-length, full-length)
- **Elma çekiciliği / Apple attraction**: faz bağımlı ağırlıklar — erken dönemde agresif (18x), geç dönemde öndeyken azaltılmış (4x), gerideyken artırılmış (16x); anında elma toplama için +600 bonus / phase-dependent weights — aggressive early (18x), reduced when ahead late (4x), boosted when behind (16x); +600 bonus for immediate apple pickup
- **Düşman kafa tehlikesi / Enemy head danger**: gerideyken ağır ceza (-9000), öndeyken orta (-3000), eşitken ara (-6000) / heavily penalized when behind (-9000), moderate when ahead (-3000), intermediate when equal (-6000)
- **Düşman erişimi / Enemy reach**: tehlikeli erişimi (-2500, düşman daha uzunken) güvenli erişimden (-400) ayırt eder / distinguishes dangerous reach (-2500 when enemy is longer) from safe reach (-400)
- **Faz bonusları / Phase bonuses**: geç oyun önde bonus (+150) güvenli oynama; geride bonus (+80) aciliyet; hafif merkez çekimi (0.2x) / late-game ahead bonus (+150) for safe play; behind bonus (+80) for urgency; slight center attraction (0.2x)

**Performans Optimizasyonları / Performance Optimizations:**
- Flood fill için kalıcı numpy boolean dizisi kullanır (her adımda set tahsisinden kaçınır) / Uses persistent numpy boolean array for flood fill (avoids set allocation each step)
- Alan `2 * gövde_uzunluğu + 20`'yi aştığında flood fill'den erken çıkış / Early exit from flood fill when area exceeds `2 * body_length + 20`
- Engel hücreleri doğrudan numpy `where` ile çıkarılır / Blocked cells extracted directly via numpy `where`

---

## Tsuchinoko (Deny Agent)

**Dosya / File:** `tsuchinoko.py` | **Sınıf / Class:** `DenyAgent`

Temel stratejisi kendi elmasını takip etmek yerine rakibin en iyi elmasını çalmak olan engelleme odaklı bir ajan.

A denial-focused agent whose core strategy is to steal the opponent's best apple rather than pursue its own.

**Öncelik Yığını (katı, ağırlıklı değil) / Priority Stack (hard, not weighted):**
1. **Tuzak Kontrolü (P0) / Trap Check (P0)** — her aday flood fill >= `gövde_uzunluğu * 1.15` geçmeli; katı kapı, istisna yok / every candidate must pass flood fill >= `body_length * 1.15`; hard gate, no exceptions
2. **A\* Mesafe (P1) / A\* Distance (P1)** — her iki yılan için 3 elmaya A* mesafesini hesaplar, düşman kafasına komşu hücreler için maliyet cezası ile / computes A* distance for both snakes to all 3 apples, with a cost penalty for cells adjacent to enemy head
3. **Hedef Belirleme (P2) / Identify Target (P2)** — rakibin doğal olarak hangi elmaya gideceğini belirler (A* ile en yakınları) / determines which apple the opponent would naturally go for (their closest by A*)
4. **Çalma (P3) / Steal (P3)** — düşmanın en iyi elmasına onlardan önce (veya +1 adım içinde) ulaşabiliyorsak, çal / if we can reach the enemy's best apple before them (or within +1 step), steal it
5. **Kendi Elması (P4) / Own Apple (P4)** — aksi halde en yakın olduğumuz elmayı al / otherwise take the apple we're closest to
6. **Yeniden Değerlendirme (P5) / Re-evaluate (P5)** — pozisyonlar değiştikçe her adımda yeniden hesaplar / recalculates every tick as positions change

**Temel Kavrayış / Key Insight:** Rakibin en iyi elmasını engellemek hem onları aç bırakır HEM de bizi besler, bu da kendi en yakın elmamızı almaktan daha değerli kılar.

Denying the opponent's best apple simultaneously starves them AND feeds us, making it more valuable than taking our own closest apple.

**Yedek / Fallback:** Hiçbir elma yolu tuzak kontrolünü geçemezse, eşitlik bozucu olarak elma mesafesi ile alan maksimizasyonuna geçer, düşman yakınlığını ve düşman erişimindeki hücreleri cezalandırır.

When no apple path passes the trap check, switches to space-maximization with apple distance as tiebreaker, penalizing enemy proximity and cells in enemy's reach.

---

## Makineciler (Exploit Agent)

**Dosya / File:** `makineciler.py` | **Sınıf / Class:** `ExploitAgent`

Agresif takip ve çok adımlı ileriye bakma güvenlik kontrolleri olan durum makinesi tabanlı bir ajan.

A state-machine agent with aggressive pursuit and multi-step lookahead safety checks.

**Durumlar / States:**
| Durum / State | Tetikleyici / Trigger | Davranış / Behavior |
|-------|---------|----------|
| **HUNT** | Varsayılan / kaybedilen liderlik — Default / lost lead | Elma kovala, daha yakınken yarış, orta düzey düşman takibi — Chase apples, contest when closer, moderate enemy tracking |
| **PRESS** | Uzunluk avantajı >= 1 — Length advantage >= 1 | Düşmana mesafeyi kapat, mobilitelerini azalt — Close distance to enemy, reduce their mobility |
| **KILL** | Uzunluk avantajı >= 2, düşman 7 hücre içinde — Length advantage >= 2, enemy within 7 cells | Düşman mobilite azaltmasını maksimize et, ağır yakın mesafe bonusu — Maximize enemy mobility reduction, heavy close-range bonus |
| **FLEE** | Baskı yaparken düşman çok uzak — Enemy too far while pressing | Merkeze git, düşmandan mesafeyi maksimize et — Move to center, maximize distance from enemy |
| **SURVIVE** | Ortalama flood fill < 3x gövde uzunluğu — Average flood fill < 3x body length | Alan için kendi kuyruğunu ve düşman kuyruğunu kovala — Chase own tail and enemy tail for space |

**Güvenlik Sistemi (Çok Adımlı) / Safety System (Multi-Step):**
- **Anlık çarpışma / Immediate collision**: kendi gövdesi, düşman gövdesi, düşman kafası ve kafa kafaya riski kontrol eder (agresif H2H'ye sadece öldürme marjı >= 2 ile izin verir) / checks own body, enemy body, enemy head, and head-to-head risk (allows aggressive H2H only with kill margin >= 2)
- **Yılan yeniden yapılandırma / Snake reconstruction**: doğru kuyruk geçişi simülasyonu için ızgaradan sıralı yılan gövdesini yeniden oluşturur / rebuilds ordered snake body from grid for accurate tail-pass simulation
- **Kuyruk geçişi farkındalığı / Tail-pass awareness**: kendi kuyruğu geçilebilir; düşman kuyruğu sadece düşman büyümeyecekse ve çok yakın değilse geçilebilir / own tail is passable; enemy tail is passable only if enemy won't grow and isn't too close
- **2 adımlı çıkış kontrolü / 2-step exit check**: hamleyi simüle eder, sonra en az bir geçerli ikinci adım olduğunu doğrular / simulates the move, then verifies at least one valid second step exists
- **3 adımlı çıkış kontrolü / 3-step exit check**: düşük flood durumlarında 3 derinlikli güvenli zincir olduğunu doğrular / for low-flood situations, verifies a 3-deep safe chain exists
- **Düşman mobilite tahmini / Enemy mobility estimation**: hamlemizi simüle ettikten sonra rakibin kalan yasal hamlelerini sayar / after simulating our move, counts opponent's remaining legal moves

**Bitirici Geçersiz Kılma / Finisher Override:** Öldürme marjı karşılandığında, en ölümcül hamleyi seçmek için tüm güvenli yönleri flood + düşman mobilite skoru ile yeniden değerlendirir.

When kill margin is met, re-evaluates all safe directions with a combined flood + enemy mobility score to pick the most lethal move.

---

## Pierdoon (Hybrid Agent)

**Dosya / File:** `pierdoon.py` | **Sınıf / Class:** `GreedyAgent`

İteratif derinleşen minimax'ı alfa-beta budama, Voronoi bölge analizi, BFS yol önbellekleme ve paralel kilit tespiti ile birleştiren hesaplama yoğun bir ajan.

A computationally intensive agent combining iterative deepening minimax with alpha-beta pruning, Voronoi territory analysis, BFS path caching, and parallel lock detection.

**Temel Sistemler / Core Systems:**
- **İteratif Derinleşen Minimax / Iterative Deepening Minimax**: 150ms zaman bütçesi ile (200ms limitinden) derinlik 9'a kadar alfa-beta budamalı arama; her derinlik önceki en iyiyi geliştirir / searches up to depth 9 with alpha-beta pruning, with a 150ms time budget (out of 200ms limit); each depth improves the previous best
- **Voronoi Bölgesi / Voronoi Territory**: her iki kafadan eşzamanlı BFS ile ızgarayı bölümler; daha az boş komşusu olan hücreler (tüneller) 0.3x'e düşürülür / simultaneous BFS from both heads to partition the grid; cells with fewer free neighbors (tunnels) are devalued to 0.3x
- **BFS Yol Önbellekleme / BFS Path Caching**: hesaplanan yolları ve BFS mesafelerini tur başına önbelleğe alır; hedef elma değişmediyse yolu yeniden kullanır / caches computed paths and BFS distances per turn; reuses path if the target apple hasn't changed
- **Paralel Kilit Tespiti / Parallel Lock Detection**: her iki yılan komşuyken 3+ ardışık tur aynı yönde hareket ederse, agresyonu düşürüp elma takibini ağır şekilde artırarak kalıbı kırar / if both snakes move in the same direction for 3+ consecutive turns while adjacent, breaks the pattern by deprioritizing aggression and heavily boosting apple pursuit

**Dinamik Ağırlık Sistemi / Dynamic Weight System:**
- Elma, bölge, agresyon, müdahale ve minimax ağırlıklarını şunlara göre ayarlar / Adjusts apple, territory, aggression, interception, and minimax weights based on:
  - Oyun fazı (erken: elma ağırlıklı; geç + geride: umutsuz elma modu) / Game phase (early: apple-heavy; late + behind: desperate apple mode)
  - Uzunluk oranı (geride: 2x elma, 0.7x bölge) / Length ratio (behind: 2x apple, 0.7x territory)
  - Büyük açık (>= 7): potansiyel beraberlik için kamikaze kafa kafaya çarpışmayı etkinleştirir / Large deficit (>= 7): enables kamikaze head-on collision for potential draws

**Elma Seçimi / Apple Selection:** Elmaları filtrelemek için BFS mesafelerini kullanır — düşmanın önce ulaşacağı elmaları terk eder (uzunlukta gerideyse riski alır). Elma çevresinin tehlike seviyesini ve bölge genişleme potansiyelini değerlendirir.

Uses BFS distances to filter apples — abandons apples the enemy will reach first (unless behind in length, then takes the risk). Evaluates danger level of apple surroundings and territory expansion potential.

---

## ML Agent

**Dosya / File:** `MLAgent.py` | **Sınıf / Class:** `MLAgent1`

Detaylı BFS tabanlı değerlendirme, elma sınıflandırması ve analiz için isteğe bağlı JSONL loglama içeren sezgisel bir ajan.

A heuristic agent with detailed BFS-based evaluation, apple classification, and optional JSONL logging for analysis.

**Elma Sınıflandırması / Apple Classification:**
- **Alınabilir / Claimable**: bizim BFS mesafemiz < düşmanınki (güvenle takip edilebilir) / our BFS distance < enemy's (safe to pursue)
- **Çekişmeli / Contested**: eşit BFS mesafesi (riskli ama değebilir) / equal BFS distance (risky but may be worth it)
- **Kayıp / Lost**: düşman daha yakın (uzunlukta geride veya geç oyun değilse atla) / enemy is closer (skip unless behind in length or late game)
- Hedef seçimi uyarlanır: gerideyken veya adım 700'ü geçince çekişmeli elmalar dahil edilir / Target selection adapts: when behind or past step 700, includes contested apples

**Çalışma Modları / Operating Modes:**
| Mod / Mode | Tetikleyici / Trigger | Odak / Focus |
|------|---------|-------|
| **Collect** | Varsayılan / Default | Hedef elmalara mesafeyi minimize et (1700x ağırlık), orta düzey alan bonusu — Minimize distance to target apples (1700x weight), moderate space bonus |
| **Pressure** | Uzunluk +2, düşman 6 hücre içinde, daha az alan — Length +2, enemy within 6, less space | Düşmana mesafeyi kapat (160x), düşman alanını azalt (35-80x) — Close distance to enemy (160x), reduce enemy space (35-80x) |
| **Kill** | Uzunluk +3, düşman 5 hücre içinde, düşman sıkışık — Length +3, enemy within 5, enemy cramped | Maksimum düşman sıkıştırma (220x mesafe, 90-180x alan), tuzaklama için büyük bonus (18000+) — Maximum enemy compression (220x distance, 90-180x space), massive bonus for trapping (18000+) |

**Temel Mekanikler / Key Mechanics:**
- `__init__`'te tüm 2500 ızgara hücresi için tam komşu arama tablosu ön hesaplar (adım başına sıfır tahsis) / Precomputes full neighbor lookup table at `__init__` for all 2500 grid cells (zero per-step allocation)
- En kötü ve en iyi durum düşman alanını hesaplamak için kendi hamle + düşman hamle kombinasyonlarını simüle eder / Simulates every combination of own move + enemy move to compute worst-case and best-case enemy space
- Düşman temas riski: öndeyken kill modunda cezalandırılır (beraberlikten kaçın), gerideyken ödüllendirilir (berabere zorla) / Enemy contact risk: penalized in kill mode when ahead (avoid draws), rewarded when behind (force draws)
- Aynı yönde devam etmek için momentum bonusu (+40) / Momentum bonus (+40) for continuing in the same direction
- Geç oyun (adım >= 700): öndeyse alan kontrolü bonusu; gerideyse ekstra elma aciliyeti / Late game (step >= 700): if ahead, bonus for space control; if behind, extra apple urgency

**Loglama / Logging:** Tam karar çözümlemesi ile adım başına JSONL logları çıkarabilir (mod, puanlar, mesafeler, elma sınıflandırması). Turnuva hızı için varsayılan olarak devre dışıdır.

Can output per-step JSONL logs with full decision breakdown (mode, scores, distances, apple classification). Disabled by default for tournament speed.

---

## Kurtlar Vadisi Fırat

**Dosya / File:** `kurtlarvadisifirat.py` | **Sınıf / Class:** `MyAgentB`

Büyüme, saldırı ve hayatta kalma arasında net stratejik geçişlere sahip mod tabanlı bir ajan.

A mode-based agent with clear strategic switching between growth, aggression, and survival.

**Stratejik Modlar / Strategic Modes:**
| Mod / Mode | Koşul / Condition | Davranış / Behavior |
|------|-----------|----------|
| **GELİŞİM** (Büyüme / Growth) | Varsayılan / Default | En yakın elmayı kovala (50x mesafe cezası), güvenlik için kendi kuyruğunu takip et (5x) — Chase nearest apple (50x distance penalty), follow own tail for safety (5x) |
| **AGRESİF** (Saldırgan / Aggressive) | Uzunluk > düşman + 2, mesafe < 12 — Length > enemy + 2, distance < 12 | Düşmana yaklaş (150x yakınlık ödülü), elmalar ikincil (10x) — Close in on enemy (150x proximity reward), apples secondary (10x) |
| **BARIŞÇIL** (Barışçıl / Peaceful) | Uzunluk <= düşman, mesafe < 10 — Length <= enemy, distance < 10 | Düşmandan uzaklaş (100x mesafe ödülü), güvenli bölge olarak kendi kuyruğuna sığın (60x) — Flee from enemy (100x distance reward), seek own tail as safe zone (60x) |

**Güvenlik Mekanikleri / Safety Mechanics:**
- Her aday hamle için flood fill (250 hücre limiti); alan < gövde uzunluğu + 2 ise -500.000 ceza / Flood fill for each candidate move (limit 250 cells); -500,000 penalty if area < body length + 2
- Kafa kafaya koruma: daha uzun değilken düşmanın komşu hücrelerine girmek için -200.000 ceza / Head-on protection: -200,000 penalty for entering enemy's adjacent cells when not longer
- Tünel tespiti: hedef hücre etrafındaki engelleri sayar; 2+ çevreleyen duvar/gövde olan hücreleri cezalandırır (engel başına -10.000) / Tunnel detection: counts obstacles around target cell; penalizes cells with 2+ surrounding walls/bodies (-10,000 per obstacle)
- Kuyruk bulma: güvenli geri çekilme noktası olarak `np.argwhere` ile kendi kuyruğunu bulur / Tail-finding: locates own tail via `np.argwhere` as a safe retreat point
