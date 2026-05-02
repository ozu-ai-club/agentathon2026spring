"""Benchmark each agent's per-step speed."""
import time
import os
from src.runner import load_agent
from src.game import SnakeGame

agents_dir = "agents"
opponent_path = "agents/examples/greedy_agent.py"

paths = []
for root, _, files in os.walk(agents_dir):
    for f in files:
        if f.endswith(".py") and not f.startswith("_"):
            paths.append(os.path.join(root, f))
paths.sort()

header = f"{'Agent':<35} {'Steps':>5} {'Time':>7} {'ms/step':>8}"
print(header)
print("-" * len(header))

for path in paths:
    name = os.path.basename(path)
    try:
        a1 = load_agent(path, 1)
        a2 = load_agent(opponent_path, 2)
        game = SnakeGame(seed=0)
        t0 = time.time()
        steps = 0
        while not game.game_over and steps < 200:
            obs1 = game.get_observation(1)
            obs2 = game.get_observation(2)
            act1 = a1.get_action(obs1)
            act2 = a2.get_action(obs2)
            game.step(act1, act2)
            steps += 1
        elapsed = time.time() - t0
        ms = elapsed / steps * 1000
        print(f"{name:<35} {steps:>5} {elapsed:>6.2f}s {ms:>7.1f}")
    except Exception as e:
        print(f"{name:<35} ERROR: {e}")
