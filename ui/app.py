"""The window and the main loop.

``python -m ui --agent <run folder> [--seed N]`` (Task 20) loads a trained
PPO or DQN agent for the Agent Spectator mode before the window opens, so a
wrong folder fails at once with a clear message. ``--seed N`` makes the
spectator play seed N, then N+1, N+2, ... (the evaluator's seeds), instead
of random seeds.

``--agent2 <run folder>`` (Task 30) loads a second agent: the spectator then
shows both agents playing the same game side by side (``CompareScreen``),
for example ``--agent <PPO run> --agent2 <DQN run>``. The window is wider.
``--eval-game K`` (Task 30) starts at the report's evaluation game K
(0-199, seed 1,000,000 + K, the ``seed`` column of ``games.csv``), then
plays K+1, K+2, ...; the same as ``--seed 1000000+K``.
``--scale N`` sets how many window pixels one logical pixel takes (default
``SCALE``), for screens where the default window is too big.

Frames run at ``FPS``. Each frame the current screen handles the events,
updates with the frame time and draws onto its logical canvas (the app's,
or the screen's own ``canvas`` when it has one), which is then scaled up by
the largest whole number that fits the window, centred, with no smoothing.
"""

import argparse
import random

import pygame

from ui.config import (CANVAS_SIZE, COMPARE_CANVAS_SIZE, EVAL_FIRST_SEED, EVAL_GAMES, FPS,
                       GAME_NAME, SCALE, SEED_COUNT)
from ui.screens import StartScreen
from ui.sprites import Sprites


class App:
    """Holds the current screen, the sprites and the UI's own seed RNG.

    ``rng`` only picks seeds for new games; it is never the global
    ``random`` state. ``agent`` (Task 20) is the loaded spectator agent
    (``ui.spectator.Agent``) or ``None``; ``first_seed`` is ``--seed``.
    ``agent2`` (Task 30) is a second agent for the side-by-side compare
    screen, or ``None``.
    """

    def __init__(self, window: pygame.Surface, rng: random.Random | None = None,
                 agent=None, first_seed: int | None = None, agent2=None) -> None:
        if agent2 is not None and agent is None:
            raise ValueError("agent2 needs agent")
        self.window = window
        self.agent = agent
        self.agent2 = agent2
        self.first_seed = first_seed
        self.canvas = pygame.Surface(CANVAS_SIZE)
        self.rng = rng if rng is not None else random.Random()
        self.sprites = Sprites()
        self.running = True
        self.screen = StartScreen(self)

    def new_seed(self) -> int:
        return self.rng.randrange(SEED_COUNT)

    def spectator_seed(self, previous: int | None = None) -> int:
        """Seed of the next spectator game.

        Without ``--seed`` a new random seed each game; with it ``first_seed``
        first, then one more than ``previous``.
        """
        if self.first_seed is None:
            return self.new_seed()
        return self.first_seed if previous is None else previous + 1

    def switch(self, screen) -> None:
        self.screen = screen

    def quit(self) -> None:
        self.running = False

    def frame(self, events, dt_ms: float) -> None:
        """One frame: events, update, draw, scale into the window."""
        for event in events:
            if event.type == pygame.QUIT:
                self.quit()
            else:
                self.screen.handle(event)
        if not self.running:
            return
        self.screen.update(dt_ms)
        canvas = getattr(self.screen, "canvas", None) or self.canvas
        self.screen.draw(canvas)
        present(canvas, self.window)

    def run(self) -> None:
        clock = pygame.time.Clock()
        while self.running:
            dt_ms = clock.tick(FPS)
            self.frame(pygame.event.get(), dt_ms)
            pygame.display.flip()


def present(canvas: pygame.Surface, window: pygame.Surface) -> None:
    """Scale ``canvas`` into ``window`` by the largest whole factor that fits, centred.

    Whole factors keep every logical pixel the same size. A canvas that
    fills the window exactly (the usual case) is simply scaled into it.
    """
    cw, ch = canvas.get_size()
    ww, wh = window.get_size()
    factor = max(1, min(ww // cw, wh // ch))
    size = (cw * factor, ch * factor)
    if size == (ww, wh):
        pygame.transform.scale(canvas, size, window)
        return
    window.fill((0, 0, 0))
    window.blit(pygame.transform.scale(canvas, size), ((ww - size[0]) // 2, (wh - size[1]) // 2))


def window_size(compare: bool, scale: int = SCALE) -> tuple[int, int]:
    """Window size for the normal canvas, or the wider compare canvas (Task 30)."""
    width, height = COMPARE_CANVAS_SIZE if compare else CANVAS_SIZE
    return width * scale, height * scale


def parse_args(argv: list | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m ui", description="The game window.")
    parser.add_argument("--agent", default=None,
                        help="run folder of a trained PPO or DQN agent (the folder "
                             "rl.evaluate_agent --run takes) for the Agent Spectator")
    parser.add_argument("--agent2", default=None,
                        help="run folder of a second PPO or DQN agent: both agents play the "
                             "same game side by side (needs --agent)")
    parser.add_argument("--seed", type=int, default=None,
                        help="spectator: play this game seed first, then the next ones")
    parser.add_argument("--eval-game", type=int, default=None,
                        help=f"spectator: start at the report's evaluation game K (0 to "
                             f"{EVAL_GAMES - 1}, seed {EVAL_FIRST_SEED:,} + K), then the next ones")
    parser.add_argument("--scale", type=int, default=SCALE,
                        help=f"window pixels per logical pixel, 1 to 6 (default {SCALE})")
    args = parser.parse_args(argv)
    if args.seed is not None and args.seed < 0:
        parser.error("--seed must be 0 or more")
    if args.agent2 is not None and args.agent is None:
        parser.error("--agent2 needs --agent")
    if not 1 <= args.scale <= 6:
        parser.error("--scale must be 1 to 6")
    if args.eval_game is not None:
        if args.seed is not None:
            parser.error("give --seed or --eval-game, not both")
        if not 0 <= args.eval_game < EVAL_GAMES:
            parser.error(f"--eval-game must be 0 to {EVAL_GAMES - 1}")
        args.seed = EVAL_FIRST_SEED + args.eval_game
    return args


def load_spectator_agent(run_dir: str):
    """The spectator's agent, or exit with a clear message (wrong folder, no torch)."""
    try:
        from ui.spectator import load_agent
        agent = load_agent(run_dir)
    except (ValueError, ImportError) as error:
        raise SystemExit(f"python -m ui: cannot load the agent from {run_dir}: {error}")
    print(f"{agent.algorithm} agent loaded from {agent.run} (danger map {agent.danger_obs}, "
          f"filter {agent.action_mask}, trap {agent.trap_bomb})")
    return agent


def main(argv: list | None = None) -> None:
    args = parse_args(argv)
    agent = load_spectator_agent(args.agent) if args.agent else None
    agent2 = load_spectator_agent(args.agent2) if args.agent2 else None
    # Display only: no mixer, so no audio device is needed.
    pygame.display.init()
    try:
        window = pygame.display.set_mode(window_size(agent2 is not None, args.scale))
        pygame.display.set_caption(GAME_NAME)
        App(window, agent=agent, first_seed=args.seed, agent2=agent2).run()
    finally:
        pygame.quit()
