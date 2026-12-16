"""Every UI constant in one place. Pure: no pygame.

All sizes are in logical pixels. Everything is drawn once at 1x onto a
``CANVAS_SIZE`` surface, then scaled up ``SCALE`` times without smoothing.
"""

from game.environment import MAP_HEIGHT, MAP_WIDTH

# Placeholder name until the team decides. Change it here only.
GAME_NAME = "BOMB ARENA"

# One game tick (one env.step) every TICK_MS while a game runs.
TICK_MS = 250
FPS = 60
# "READY..." then "GO!" before the first tick of every game, clock frozen.
READY_MS = 1000
GO_MS = 300

# Every new game draws its seed from the UI's own RNG in range(SEED_COUNT).
SEED_COUNT = 1_000_000

TILE = 16
SCALE = 3
MARGIN = 8

ARENA_X = MARGIN
ARENA_Y = MARGIN
ARENA_W = MAP_WIDTH * TILE
ARENA_H = MAP_HEIGHT * TILE

PANEL_X = ARENA_X + ARENA_W + MARGIN
PANEL_W = 88
PANEL_Y = MARGIN
PANEL_H = ARENA_H

CANVAS_W = PANEL_X + PANEL_W + MARGIN
CANVAS_H = ARENA_Y + ARENA_H + MARGIN
CANVAS_SIZE = (CANVAS_W, CANVAS_H)
WINDOW_SIZE = (CANVAS_W * SCALE, CANVAS_H * SCALE)

# Compare screen (Task 30): two agents' arenas side by side, a header line
# over each and an info line under each, on a wider canvas of its own.
COMPARE_HEADER_Y = MARGIN
COMPARE_ARENA_Y = COMPARE_HEADER_Y + 14
COMPARE_ARENA_X = (MARGIN, MARGIN + ARENA_W + MARGIN)
COMPARE_INFO_Y = COMPARE_ARENA_Y + ARENA_H + 6
COMPARE_FOOTER_Y = COMPARE_INFO_Y + 10
COMPARE_CANVAS_W = COMPARE_ARENA_X[1] + ARENA_W + MARGIN
COMPARE_CANVAS_H = COMPARE_FOOTER_Y + 5 + MARGIN
COMPARE_CANVAS_SIZE = (COMPARE_CANVAS_W, COMPARE_CANVAS_H)
COMPARE_WINDOW_SIZE = (COMPARE_CANVAS_W * SCALE, COMPARE_CANVAS_H * SCALE)

# The report's evaluation games (Task 30, ``--eval-game K``): rl.eval_protocol
# plays seeds EVAL_FIRST_SEED .. EVAL_FIRST_SEED + EVAL_GAMES - 1 at every
# level (rl.seeds.EVAL_SEEDS, eval_protocol.DEFAULT_GAMES; a test keeps these equal).
EVAL_FIRST_SEED = 1_000_000
EVAL_GAMES = 200


def eval_game(seed: int) -> int | None:
    """Index (0-199) of ``seed`` among the report's evaluation games, else ``None``."""
    index = seed - EVAL_FIRST_SEED
    return index if 0 <= index < EVAL_GAMES else None
