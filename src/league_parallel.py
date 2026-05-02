"""Parallel round-robin tournament runner with live per-game progress."""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import combinations
from multiprocessing import Value
from typing import Any

from src.runner import load_agent, agent_name_from_path
from src.game import SnakeGame


# Shared counter — incremented by workers after each game
_game_counter = None


def _init_worker(counter):
    """Initialize shared counter in each worker process."""
    global _game_counter
    _game_counter = counter


def _run_matchup(args: tuple) -> dict:
    """Run all games for one matchup. Agents loaded once, reused for all games."""
    path_i, path_j, name_i, name_j, games_per_match, matchup_idx = args

    wins_i = 0
    wins_j = 0
    draws = 0
    apples_i = 0
    apples_j = 0
    game_logs = []

    # Load agents ONCE per matchup (not per game)
    try:
        agent_i_p1 = load_agent(path_i, 1)
        agent_j_p2 = load_agent(path_j, 2)
        agent_j_p1 = load_agent(path_j, 1)
        agent_i_p2 = load_agent(path_i, 2)
    except Exception as e:
        return {
            "name_i": name_i, "name_j": name_j,
            "wins_i": 0, "wins_j": 0, "draws": games_per_match,
            "apples_i": 0, "apples_j": 0, "games": [],
            "error": str(e),
        }

    for game_num in range(games_per_match):
        if game_num % 2 == 0:
            agent1, agent2 = agent_i_p1, agent_j_p2
            p1_name, p2_name = name_i, name_j
        else:
            agent1, agent2 = agent_j_p1, agent_i_p2
            p1_name, p2_name = name_j, name_i

        # Reset agent state if they have it
        if hasattr(agent1, 'prev_head'):
            agent1.prev_head = None
            agent1.direction = 1  # RIGHT
        if hasattr(agent2, 'prev_head'):
            agent2.prev_head = None
            agent2.direction = 3  # LEFT
        if hasattr(agent1, 'last_direction'):
            agent1.last_direction = 1
        if hasattr(agent2, 'last_direction'):
            agent2.last_direction = 3

        seed = matchup_idx * 100000 + game_num
        game = SnakeGame(seed=seed)

        result = None
        while not game.game_over:
            obs1 = game.get_observation(1)
            obs2 = game.get_observation(2)
            try:
                a1 = agent1.get_action(obs1)
            except Exception:
                a1 = game.snake1.direction
            try:
                a2 = agent2.get_action(obs2)
            except Exception:
                a2 = game.snake2.direction
            result = game.step(a1, a2)

        if result is None:
            result = game._status()

        winner_id = result.get("winner")
        if winner_id == 1:
            winner_name = p1_name
        elif winner_id == 2:
            winner_name = p2_name
        else:
            winner_name = None

        if winner_name == name_i:
            wins_i += 1
        elif winner_name == name_j:
            wins_j += 1
        else:
            draws += 1

        if game_num % 2 == 0:
            apples_i += result["p1_apples"]
            apples_j += result["p2_apples"]
        else:
            apples_j += result["p1_apples"]
            apples_i += result["p2_apples"]

        game_logs.append({
            "matchup": f"{name_i} vs {name_j}",
            "game_num": game_num + 1,
            "p1": p1_name, "p2": p2_name,
            "seed": seed, "winner": winner_name,
            "steps": result["step"],
            "p1_length": result["p1_length"],
            "p2_length": result["p2_length"],
            "p1_apples": result["p1_apples"],
            "p2_apples": result["p2_apples"],
        })

        # Increment shared counter
        if _game_counter is not None:
            with _game_counter.get_lock():
                _game_counter.value += 1

    return {
        "name_i": name_i, "name_j": name_j,
        "wins_i": wins_i, "wins_j": wins_j, "draws": draws,
        "apples_i": apples_i, "apples_j": apples_j,
        "games": game_logs,
    }


def discover_agents(teams_dir: str) -> list[str]:
    agents = []
    for root, _, files in os.walk(teams_dir):
        for filename in files:
            if filename.endswith(".py") and not filename.startswith("_"):
                agents.append(os.path.join(root, filename))
    return sorted(agents)


def _is_tty():
    return hasattr(sys.stdout, "isatty") and sys.stdout.isatty()


def _print_dashboard(standings, completed_matchups, total_matchups,
                     total_games, done_games, t0):
    """Print live dashboard to terminal."""
    elapsed = time.time() - t0
    done_mu = len(completed_matchups)

    if _is_tty():
        sys.stdout.write("\033[2J\033[H")

    print(f"{'=' * 78}")
    print(f"  SNAKE LEAGUE — LIVE TRACKER")
    print(f"{'=' * 78}")

    # Overall progress bar
    pct = done_games / total_games * 100 if total_games > 0 else 0
    bar_len = 40
    filled = int(bar_len * done_games / total_games) if total_games > 0 else 0
    bar = "█" * filled + "░" * (bar_len - filled)
    print(f"  {bar}  {pct:.1f}%")
    print(f"  Games: {done_games}/{total_games}  |  "
          f"Matchups: {done_mu}/{total_matchups}  |  "
          f"Elapsed: {elapsed:.0f}s", end="")
    if done_games > 0:
        rate = done_games / elapsed
        eta = (total_games - done_games) / rate
        print(f"  |  {rate:.0f} games/s  |  ETA: ~{eta:.0f}s")
    else:
        print()
    print()

    # Live leaderboard
    board = sorted(
        [{"name": n, **s} for n, s in standings.items()],
        key=lambda x: (x["points"], x["total_apples"]),
        reverse=True,
    )
    print(f"  {'#':<4}{'Name':<28}{'Pts':<9}{'W':<7}{'D':<7}{'L':<7}{'WR%':<7}{'Apples'}")
    print(f"  {'-' * 75}")
    for i, e in enumerate(board, 1):
        gp = e["games_played"]
        wr = e["wins"] / gp * 100 if gp > 0 else 0
        print(f"  {i:<4}{e['name']:<28}{e['points']:<9.1f}"
              f"{e['wins']:<7}{e['draws']:<7}{e['losses']:<7}"
              f"{wr:<7.1f}{e['total_apples']}")
    print()

    # Recently completed matchups
    recent = completed_matchups[-8:]
    if recent:
        print(f"  COMPLETED ({done_mu}/{total_matchups}):")
        print(f"  {'-' * 75}")
        for m in recent:
            dom = " ★" if m["dominance"] else ""
            print(f"    {m['name_i']:<26} {m['wins_i']:>4}W {m['draws']:>3}D {m['wins_j']:>4}L"
                  f"    {m['name_j']}{dom}")

    sys.stdout.flush()


def run_league_parallel(teams_dir: str, games_per_match: int, output_dir: str,
                        workers: int = None) -> None:
    agent_paths = discover_agents(teams_dir)

    if len(agent_paths) < 2:
        print(f"Need at least 2 agents in {teams_dir}, found {len(agent_paths)}")
        return

    agent_names = [agent_name_from_path(p) for p in agent_paths]
    n = len(agent_paths)
    matchups = list(combinations(range(n), 2))
    total_matchups = len(matchups)
    total_games = total_matchups * games_per_match

    if workers is None:
        workers = min(os.cpu_count() or 4, total_matchups)

    # Shared game counter for live progress
    counter = Value('i', 0)

    # Build work items
    work = []
    matchup_names = {}
    for idx, (i, j) in enumerate(matchups):
        name_i, name_j = agent_names[i], agent_names[j]
        matchup_names[idx] = (name_i, name_j)
        work.append((
            agent_paths[i], agent_paths[j],
            name_i, name_j,
            games_per_match, idx,
        ))

    # Initialize standings
    standings: dict[str, dict[str, Any]] = {}
    for name in agent_names:
        standings[name] = {
            "points": 0.0, "wins": 0, "draws": 0, "losses": 0,
            "total_apples": 0, "games_played": 0,
        }

    match_log = []
    completed_matchups = []
    dominance_threshold = games_per_match // 2
    tty = _is_tty()
    t0 = time.time()

    print(f"League: {n} agents, {total_matchups} matchups, {total_games} games, "
          f"{workers} workers", flush=True)

    with ProcessPoolExecutor(max_workers=workers,
                             initializer=_init_worker,
                             initargs=(counter,)) as pool:
        futures = {pool.submit(_run_matchup, w): w for w in work}
        pending = set(futures.keys())

        last_print = 0
        while pending:
            # Check for completed futures
            newly_done = {f for f in pending if f.done()}

            for future in newly_done:
                pending.discard(future)
                res = future.result()
                ni, nj = res["name_i"], res["name_j"]
                wi, wj, dr = res["wins_i"], res["wins_j"], res["draws"]
                total = wi + wj + dr

                standings[ni]["wins"] += wi
                standings[ni]["losses"] += wj
                standings[ni]["draws"] += dr
                standings[ni]["games_played"] += total
                standings[ni]["total_apples"] += res["apples_i"]

                standings[nj]["wins"] += wj
                standings[nj]["losses"] += wi
                standings[nj]["draws"] += dr
                standings[nj]["games_played"] += total
                standings[nj]["total_apples"] += res["apples_j"]

                mul_i = 1.25 if wi > dominance_threshold else 1.0
                mul_j = 1.25 if wj > dominance_threshold else 1.0
                standings[ni]["points"] += wi * mul_i + dr * 0.25
                standings[nj]["points"] += wj * mul_j + dr * 0.25

                match_log.extend(res["games"])

                completed_matchups.append({
                    "name_i": ni, "name_j": nj,
                    "wins_i": wi, "wins_j": wj, "draws": dr,
                    "dominance": wi > dominance_threshold or wj > dominance_threshold,
                })

            # Update display every 0.5s
            now = time.time()
            if now - last_print >= 0.5:
                done_games = counter.value
                if tty:
                    _print_dashboard(standings, completed_matchups, total_matchups,
                                     total_games, done_games, t0)
                else:
                    elapsed = now - t0
                    done_mu = len(completed_matchups)
                    rate = done_games / elapsed if elapsed > 0 else 0
                    print(f"  Games: {done_games}/{total_games}  |  "
                          f"Matchups: {done_mu}/{total_matchups}  |  "
                          f"{rate:.0f} g/s  |  {elapsed:.0f}s", flush=True)
                last_print = now

            if pending:
                time.sleep(0.3)

    elapsed = time.time() - t0

    # Build final leaderboard
    leaderboard = sorted(
        [{"name": name, **stats} for name, stats in standings.items()],
        key=lambda x: (x["points"], x["total_apples"]),
        reverse=True,
    )
    for rank, entry in enumerate(leaderboard, 1):
        entry["rank"] = rank

    # Save
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "leaderboard.json"), "w") as f:
        json.dump(leaderboard, f, indent=2)
    with open(os.path.join(output_dir, "match_log.json"), "w") as f:
        json.dump(match_log, f, indent=2)

    # Final results
    if _is_tty():
        sys.stdout.write("\033[2J\033[H")

    print(f"\n{'=' * 78}")
    print(f"  SNAKE LEAGUE — FINAL RESULTS")
    print(f"  {total_games} games across {total_matchups} matchups in {elapsed:.0f}s")
    print(f"  ({workers} workers)")
    print(f"{'=' * 78}")
    print()
    print(f"  {'Rank':<6}{'Name':<28}{'Points':<10}{'W':<7}{'D':<7}{'L':<7}{'WR%':<7}{'Apples'}")
    print(f"  {'-' * 78}")
    for e in leaderboard:
        gp = e["games_played"]
        wr = e["wins"] / gp * 100 if gp > 0 else 0
        print(f"  {e['rank']:<6}{e['name']:<28}{e['points']:<10.1f}"
              f"{e['wins']:<7}{e['draws']:<7}{e['losses']:<7}"
              f"{wr:<7.1f}{e['total_apples']}")
    print()

    # Head-to-head
    print(f"  ALL MATCHUPS:")
    print(f"  {'-' * 78}")
    for m in sorted(completed_matchups, key=lambda x: (x["name_i"], x["name_j"])):
        dom = " ★" if m["dominance"] else ""
        print(f"    {m['name_i']:<26} {m['wins_i']:>4}W {m['draws']:>3}D {m['wins_j']:>4}L"
              f"    {m['name_j']}{dom}")
    print()
    print(f"  ★ = dominance bonus (>{dominance_threshold} wins → 1.25x per win)")
    print(f"  Results saved to {output_dir}/", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Parallel round-robin snake league")
    parser.add_argument("--teams-dir", required=True, help="Directory with agent files")
    parser.add_argument("--games-per-match", type=int, default=1000,
                        help="Games per matchup (default: 1000)")
    parser.add_argument("--output", default="results/", help="Output directory")
    parser.add_argument("--workers", type=int, default=None,
                        help="Number of parallel workers (default: CPU count)")
    args = parser.parse_args()

    run_league_parallel(args.teams_dir, args.games_per_match, args.output,
                        workers=args.workers)


if __name__ == "__main__":
    main()
