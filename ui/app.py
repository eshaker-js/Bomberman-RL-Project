"""The window and the main loop.

``python -m ui --agent <run folder> [--seed N]`` (Task 20) loads a trained
PPO agent for the Agent Spectator mode before the window opens, so a wrong
folder fails at once with a clear message. ``--seed N`` makes the spectator
play seed N, then N+1, N+2, ... (the evaluator's seeds), instead of random
seeds.

Frames run at ``FPS``. Each frame the current screen handles the events,
updates with the frame time and draws onto the logical canvas, which is
then scaled ``SCALE`` times into the window with no smoothing.
"""

import argparse
import random

import pygame

from ui.config import CANVAS_SIZE, FPS, GAME_NAME, SEED_COUNT, WINDOW_SIZE
from ui.screens import StartScreen
from ui.sprites import Sprites


class App:
    """Holds the current screen, the sprites and the UI's own seed RNG.

    ``rng`` only picks seeds for new games; it is never the global
    ``random`` state. ``agent`` (Task 20) is the loaded spectator agent
    (``ui.spectator.Agent``) or ``None``; ``first_seed`` is ``--seed``.
    """

    def __init__(self, window: pygame.Surface, rng: random.Random | None = None,
                 agent=None, first_seed: int | None = None) -> None:
        self.window = window
        self.agent = agent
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
        self.screen.draw(self.canvas)
        pygame.transform.scale(self.canvas, self.window.get_size(), self.window)

    def run(self) -> None:
        clock = pygame.time.Clock()
        while self.running:
            dt_ms = clock.tick(FPS)
            self.frame(pygame.event.get(), dt_ms)
            pygame.display.flip()


def parse_args(argv: list | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m ui", description="The game window.")
    parser.add_argument("--agent", default=None,
                        help="run folder of a trained PPO or DQN agent (the folder "
                             "rl.evaluate_agent --run takes) for the Agent Spectator")
    parser.add_argument("--seed", type=int, default=None,
                        help="spectator: play this game seed first, then the next ones")
    args = parser.parse_args(argv)
    if args.seed is not None and args.seed < 0:
        parser.error("--seed must be 0 or more")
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
    # Display only: no mixer, so no audio device is needed.
    pygame.display.init()
    try:
        window = pygame.display.set_mode(WINDOW_SIZE)
        pygame.display.set_caption(GAME_NAME)
        App(window, agent=agent, first_seed=args.seed).run()
    finally:
        pygame.quit()
