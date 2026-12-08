"""Agent Spectator screens (Task 20): menu path, speed, next game, score, timeout.

Runs with SDL's dummy video driver and a stand-in policy (no model, no
torch). Skipped with a clear reason when pygame, numpy or gymnasium is
missing.
"""

import os
import random
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

try:
    import gymnasium  # noqa: F401
    import pygame
except ImportError:
    pygame = None

SKIP = "pygame/numpy/gymnasium not installed; spectator screen tests skipped"
if pygame is not None:
    UP, DOWN, ENTER, ESC, SPACE, RIGHT = (pygame.K_UP, pygame.K_DOWN, pygame.K_RETURN,
                                          pygame.K_ESCAPE, pygame.K_SPACE, pygame.K_RIGHT)


def key(k):
    return pygame.event.Event(pygame.KEYDOWN, key=k)


class Walker:
    """Stand-in policy: walks in a cycle and bombs every 7th tick."""

    def reset(self) -> None:
        pass

    def act(self, obs, state: dict) -> int:
        if state["steps"] % 7 == 6:
            return 5
        return (state["steps"] // 3) % 4


class Waiter:
    def reset(self) -> None:
        pass

    def act(self, obs, state: dict) -> int:
        return 4


def stub_agent(policy=None):
    from ui.spectator import Agent
    return Agent(Path("stub"), policy or Walker(), False, "off", False)


@unittest.skipIf(pygame is None, SKIP)
class SpectatorTestCase(unittest.TestCase):
    FIRST_SEED = None

    @classmethod
    def setUpClass(cls):
        pygame.display.init()
        from ui.config import WINDOW_SIZE
        cls.window = pygame.display.set_mode(WINDOW_SIZE)

    @classmethod
    def tearDownClass(cls):
        pygame.display.quit()

    def setUp(self):
        from ui.app import App
        self.agent = stub_agent()
        self.app = App(self.window, random.Random(3), agent=self.agent,
                       first_seed=self.FIRST_SEED)

    def frame(self, keys=(), dt=16):
        self.app.frame([key(k) for k in keys], dt)

    def skip_ready(self):
        from ui.config import READY_MS
        self.frame(dt=READY_MS)

    def open_spectator(self, choice: int = 0):
        """Start screen -> Agent Spectator -> opponent ``choice``; READY/GO skipped."""
        self.frame([DOWN, DOWN, ENTER] + [DOWN] * choice + [ENTER], dt=0)
        self.skip_ready()
        return self.app.screen

    def short_game(self, policy=None, max_steps=6, seed=1):
        """A spectator screen on a game that times out after ``max_steps``."""
        from ui.screens import SpectatorScreen
        from ui.spectator import SpectatorSession
        session = SpectatorSession(stub_agent(policy or Waiter()), "random", seed,
                                   max_steps=max_steps)
        screen = SpectatorScreen(self.app, session)
        self.app.switch(screen)
        self.skip_ready()
        return screen

    def finish(self, screen):
        for _ in range(40):
            if screen.finished:
                return
            self.frame(dt=250)
        self.fail("the game did not finish")


class TestMenu(SpectatorTestCase):
    def test_spectator_opens_the_opponent_choice(self):
        from ui.screens import SpectatorOpponentScreen
        self.frame([DOWN, DOWN, ENTER])
        self.assertIsInstance(self.app.screen, SpectatorOpponentScreen)
        self.assertEqual(self.app.screen.menu.options, ["RULE", "NOISY10", "RANDOM", "TABLE"])
        self.frame()
        self.frame([ESC])
        from ui.screens import StartScreen
        self.assertIsInstance(self.app.screen, StartScreen)

    def test_each_choice_plays_its_opponents(self):
        from ui.screens import SpectatorScreen
        expected = ["rule", "noisy10", "random", ["rule", "noisy10", "noisy10"]]
        for index, opponents in enumerate(expected):
            with self.subTest(opponents=opponents):
                self.setUp()
                screen = self.open_spectator(index)
                self.assertIsInstance(screen, SpectatorScreen)
                self.assertEqual(screen.session.opponents, opponents)
                self.assertIs(screen.session.agent, self.agent)
                self.frame()  # draws the opponent labels

    def test_without_an_agent_the_page_says_so(self):
        from ui.app import App
        from ui.screens import NotReadyScreen
        self.app = App(self.window, random.Random(3))
        self.frame([DOWN, DOWN, ENTER])
        self.assertIsInstance(self.app.screen, NotReadyScreen)
        self.frame()


class TestPlaying(SpectatorTestCase):
    FIRST_SEED = 5

    def test_plays_by_itself_and_ignores_the_keyboard(self):
        from ui.spectator import SpectatorSession
        screen = self.open_spectator(0)
        self.assertEqual(screen.session.seed, 5)
        for k in (RIGHT, SPACE, UP, RIGHT, None, SPACE, None, None):
            self.frame([k] if k else [], dt=250)
        reference = SpectatorSession(stub_agent(), "rule", 5)
        for _ in range(8):
            reference.advance()
        self.assertEqual(screen.session.cur, reference.cur)

    def test_speed_keys(self):
        screen = self.open_spectator(0)
        self.frame(dt=250)
        self.assertEqual(screen.session.cur["steps"], 1)
        self.frame([pygame.K_2], dt=125)
        self.assertEqual((screen.speed, screen.session.cur["steps"]), (2, 2))
        self.frame([pygame.K_4], dt=62)
        self.assertEqual((screen.speed, screen.session.cur["steps"]), (4, 3))
        self.frame([pygame.K_1], dt=125)
        self.assertEqual((screen.speed, screen.session.cur["steps"]), (1, 3))
        self.frame(dt=125)
        self.assertEqual(screen.session.cur["steps"], 4)

    def test_speed_is_kept_for_the_next_game(self):
        screen = self.open_spectator(0)
        self.frame([pygame.K_4])
        self.frame([pygame.K_n])
        self.assertEqual((screen.speed, screen.clock.tick_ms), (4, 62))

    def test_n_starts_the_next_seed(self):
        screen = self.open_spectator(0)
        self.frame(dt=250)
        self.frame([pygame.K_n])
        self.assertEqual(screen.session.seed, 6)
        self.assertEqual(screen.session.cur["steps"], 0)
        self.assertGreater(screen.ready_ms, 0)
        self.frame([pygame.K_n])
        self.assertEqual(screen.session.seed, 7)

    def test_pause_menu_next_game(self):
        screen = self.open_spectator(0)
        self.frame(dt=250)
        self.frame([ESC])
        self.assertEqual(screen.pause_menu.options, ["RESUME", "RESTART", "NEXT GAME", "MENU"])
        self.frame([DOWN, DOWN, ENTER])
        self.assertFalse(screen.paused)
        self.assertEqual(screen.session.seed, 6)

    def test_pause_freezes_the_game(self):
        screen = self.open_spectator(0)
        self.frame([ESC])
        for _ in range(5):
            self.frame(dt=250)
        self.assertEqual(screen.session.cur["steps"], 0)
        self.frame([pygame.K_4])  # no speed change while paused
        self.assertEqual(screen.speed, 1)


class TestDangerOverlay(SpectatorTestCase):
    def test_d_toggles_the_overlay_and_it_draws_all_game(self):
        from ui.screens import SpectatorScreen
        from ui.spectator import Agent, SpectatorSession
        agent = Agent(Path("stub"), Walker(), False, "cautious", False)
        screen = SpectatorScreen(self.app, SpectatorSession(agent, "rule", 3, max_steps=120))
        self.app.switch(screen)
        self.assertFalse(screen.show_danger)
        self.frame([pygame.K_d])
        self.assertTrue(screen.show_danger)
        self.skip_ready()
        while not screen.finished:
            self.frame(dt=125)
        self.frame()
        self.frame([pygame.K_n])
        self.assertTrue(screen.show_danger)  # kept for the next game
        self.frame([pygame.K_d])
        self.assertFalse(screen.show_danger)

    def test_overlay_text(self):
        from ui.spectator import Overlay
        screen = self.short_game()
        self.assertEqual(screen.overlay_text(Overlay({}, True, None, False, (1, 1), None)),
                         "LAST MOVE -   BOMB SAFE   NO FILTER")
        self.assertEqual(screen.overlay_text(Overlay({}, True, ("UP", "BOMB"), False, (1, 1),
                                                     "LEFT")),
                         "LAST MOVE LEFT   BOMB BLOCKED")
        self.assertEqual(screen.overlay_text(Overlay({}, True, (), False, (1, 1), "UP")),
                         "LAST MOVE UP   BOMB OK")
        self.assertEqual(screen.overlay_text(Overlay({}, True, ("UP",), True, (1, 1), "UP")),
                         "LAST MOVE UP   TRAP: BOMB FORCED")


class TestResult(SpectatorTestCase):
    def test_timeout_ends_the_game_and_counts(self):
        screen = self.short_game()
        self.finish(screen)
        self.assertEqual(screen.session.result, "timeout")
        self.assertEqual(screen.score.counts["timeout"], 1)
        self.assertEqual(screen.result_menu.options, ["NEXT GAME", "RESTART", "MENU"])
        self.frame()  # draws the TIMEOUT banner and dialog
        self.assertEqual(screen.status_text(), "WIN 0  LOSS 0  DRAW 0  TIMEOUT 1  1X")

    def test_replay_does_not_count_again(self):
        screen = self.short_game()
        self.finish(screen)
        self.frame([DOWN, ENTER])  # RESTART
        self.assertFalse(screen.finished)
        self.skip_ready()
        self.finish(screen)
        self.assertEqual(screen.score.games, 1)

    def test_next_game_from_the_result_dialog(self):
        screen = self.short_game(seed=1)
        self.finish(screen)
        self.frame([ENTER])  # NEXT GAME
        self.assertFalse(screen.finished)
        self.assertNotEqual(screen.session.seed, 1)
        self.skip_ready()
        self.finish(screen)
        self.assertEqual(screen.score.games, 2)

    def test_result_menu_back_to_start(self):
        from ui.screens import StartScreen
        screen = self.short_game()
        self.finish(screen)
        self.frame([DOWN, DOWN, ENTER])
        self.assertIsInstance(self.app.screen, StartScreen)

    def test_a_real_outcome_is_counted_by_its_name(self):
        screen = self.short_game(policy=Walker(), max_steps=800, seed=2)
        self.frame([pygame.K_4])
        for _ in range(900):
            if screen.finished:
                break
            self.frame(dt=62)
        self.assertTrue(screen.finished)
        result = screen.session.result
        self.assertEqual(screen.score.counts[result], 1)
        self.frame()


class TestCommandLine(unittest.TestCase):
    @unittest.skipIf(pygame is None, SKIP)
    def test_seeds_with_and_without_first_seed(self):
        from ui.app import App
        surface = pygame.Surface((1, 1))
        app = App(surface, random.Random(0), first_seed=10)
        self.assertEqual([app.spectator_seed(), app.spectator_seed(10), app.spectator_seed(11)],
                         [10, 11, 12])
        free = App(surface, random.Random(0))
        expected = random.Random(0)
        self.assertEqual(free.spectator_seed(3), expected.randrange(1_000_000))

    @unittest.skipIf(pygame is None, SKIP)
    def test_arguments(self):
        from ui.app import parse_args
        args = parse_args(["--agent", "runs/x", "--seed", "4"])
        self.assertEqual((args.agent, args.seed), ("runs/x", 4))
        self.assertEqual((parse_args([]).agent, parse_args([]).seed), (None, None))
        with self.assertRaises(SystemExit):
            parse_args(["--seed", "-1"])

    @unittest.skipIf(pygame is None, SKIP)
    def test_a_bad_agent_folder_exits_with_a_message(self):
        from ui.app import load_spectator_agent
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SystemExit) as caught:
                load_spectator_agent(tmp)
        self.assertIn("cannot load the agent", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
