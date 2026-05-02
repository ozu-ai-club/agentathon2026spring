"""Regenerate index.html's inline data block from leaderboard.json.

Usage:
    python results/build.py
"""

import json
import re
from pathlib import Path

HERE = Path(__file__).parent
JSON_PATH = HERE / "leaderboard.json"
HTML_PATH = HERE / "index.html"

START = "// BEGIN GENERATED DATA"
END = "// END GENERATED DATA"


def main() -> None:
    rows = json.loads(JSON_PATH.read_text())
    rows = [{**r, "name": r["name"].strip()} for r in rows]

    name_w = max(len(r["name"]) for r in rows)
    pts_w = max(len(f"{r['points']:.2f}") for r in rows)
    int_widths = {k: max(len(str(r[k])) for r in rows) for k in
                  ("rank", "wins", "draws", "losses", "total_apples", "games_played")}

    lines = ["      const data = ["]
    for r in rows:
        name_field = f'"{r["name"]}",'.ljust(name_w + 3)
        lines.append(
            f'        {{ rank: {r["rank"]:>{int_widths["rank"]}}, '
            f'name: {name_field} '
            f'points: {r["points"]:>{pts_w}.2f}, '
            f'wins: {r["wins"]:>{int_widths["wins"]}}, '
            f'draws: {r["draws"]:>{int_widths["draws"]}}, '
            f'losses: {r["losses"]:>{int_widths["losses"]}}, '
            f'total_apples: {r["total_apples"]:>{int_widths["total_apples"]}}, '
            f'games_played: {r["games_played"]:>{int_widths["games_played"]}} }},'
        )
    lines.append("      ];")
    new_block = f"      {START}\n" + "\n".join(lines) + f"\n      {END}"

    html = HTML_PATH.read_text()
    pattern = re.compile(
        rf"\s*{re.escape(START)}.*?{re.escape(END)}",
        re.DOTALL,
    )
    if not pattern.search(html):
        raise SystemExit(f"Markers not found in {HTML_PATH}: {START} ... {END}")

    HTML_PATH.write_text(pattern.sub("\n" + new_block, html))
    print(f"Updated {HTML_PATH} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
