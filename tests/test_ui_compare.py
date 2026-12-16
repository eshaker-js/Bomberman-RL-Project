"""Two agents side by side (Task 30): CompareSession, CompareScreen, --agent2.

Stand-in policies, no model and no torch. The session tests need numpy and
gymnasium; the screen tests also need pygame (SDL's dummy video driver).
"""

import os
import random
import sys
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
    import numpy as np  # noqa: F401
except ImportError:  # pragma: no cover - depends on the machine
    gymnasium = None
try:
    import pygame
except ImportError:  # pragma: no cover - depends on the machine
    pygame = None

NO_GYM = "numpy/gymnasium not installed; compare tests skipped"
NO_PYGAME = "pygame/numpy/gymnasium not installed; compare screen tests skipped"

if gymnasium is not None:
    from ui.spectator import Agent, CompareSession, SpectatorSession


class Walker:
    """Walks in a cycle and bombs every 7th tick: dies or wins sooner or later."""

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


def stub_agent(policy, algorithm=""):
    return Agent(Path("stub"), policy, False, "off", False, algorithm)


def play_out(session) -> list:
    states = [session.cur]
    while not session.over:
        states.append(session.advance())
    return states


def compare_play_out(session) -> list:
    """Every side's states, advancing the compare session as one."""
    states = [[side.cur] for side in session.sides]
    while not session.over:
        moved = session.advance()
        for index, side in enumerate(session.sides):
            if moved[index]:
                states[index].append(side.cur)
    return states


@unittest.skipIf(gymnasium is None, NO_GYM)
class TestCompareSession(unittest.TestCase):
    def test_each_side_is_its_own_spectator_game(self):
        for opponents in ("rule", "random", ["rule", "noisy10", "noisy10"]):
            for seed in (0, 4):
                with self.subTest(opponents=opponents, seed=seed):
                    agents = [stub_agent(Walker()), stub_agent(Waiter())]
                    compare = CompareSession(agents, opponents, seed, max_steps=60)
                    both = compare_play_out(compare)
                    for index, policy in enumerate((Walker(), Waiter())):
                        alone = SpectatorSession(stub_agent(policy), opponents, seed,
                                                 max_steps=60)
                        self.assertEqual(both[index], play_out(alone))

    def test_same_start_for_both_sides(self):
        compare = CompareSession([stub_agent(Walker()), stub_agent(Waiter())], "rule", 7)
        self.assertEqual(compare.sides[0].cur, compare.sides[1].cur)
        self.assertEqual(compare.seed, 7)

    def test_over_only_when_both_are(self):
        compare = CompareSession([stub_agent(Waiter()), stub_agent(Waiter())], "random", 1,
                                 max_steps=4)
        compare.sides[0].advance()
        self.assertFalse(compare.over)
        for _ in range(10):
            compare.advance()
        self.assertTrue(compare.over)
        self.assertEqual(compare.results, ["timeout", "timeout"])
        self.assertEqual(compare.advance(), [False, False])

    def test_restart_and_new_game(self):
        compare = CompareSession([stub_agent(Walker()), stub_agent(Waiter())], "rule", 2,
                                 max_steps=30)
        first = compare_play_out(compare)
        compare.restart()
        self.assertEqual(compare_play_out(compare), first)
        compare.new_game(5)
        self.assertEqual([side.seed for side in compare.sides], [5, 5])

    def test_needs_two_agents(self):
        with self.assertRaises(ValueError):
            CompareSession([stub_agent(Walker())], "rule", 0)

    def test_short_names(self):
        self.assertEqual(stub_agent(Waiter(), "MaskablePPO").short_name, "PPO")
        self.assertEqual(stub_agent(Waiter(), "DoubleDQN").short_name, "DQN")
        self.assertEqual(stub_agent(Waiter()).short_name, "")


def key(k):
    return pygame.event.Event(pygame.KEYDOWN, key=k)


@unittest.skipIf(pygame is None or gymnasium is None, NO_PYGAME)
class CompareScreenCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pygame.display.init()
        from ui.app import window_size
        cls.window = pygame.display.set_mode(window_size(True))

    @classmethod
    def tearDownClass(cls):
        pygame.display.quit()

    def setUp(self):
        from ui.app import App
        self.app = App(self.window, random.Random(3), first_seed=11,
                       agent=stub_agent(Walker(), "MaskablePPO"),
                       agent2=stub_agent(Waiter(), "DQN"))

    def frame(self, keys=(), dt=16):
        self.app.frame([key(k) for k in keys], dt)

    def skip_ready(self):
        from ui.config import READY_MS
        self.frame(dt=READY_MS)

    def short_game(self, max_steps=6, seed=1, policies=(Waiter, Waiter)):
        from ui.screens import CompareScreen
        agents = [stub_agent(policies[0](), "PPO"), stub_agent(policies[1](), "DQN")]
        screen = CompareScreen(self.app, CompareSession(agents, "random", seed,
                                                        max_steps=max_steps))
        self.app.switch(screen)
        self.skip_ready()
        return screen

    def finish(self, screen, limit=200):
        for _ in range(limit):
            if screen.finished:
                return
            self.frame(dt=250)
        self.fail("the compare game did not finish")


class TestCompareScreen(CompareScreenCase):
    def test_menu_opens_the_compare_screen_with_both_agents(self):
        from ui.screens import CompareScreen
        # start -> AGENT SPECTATOR -> agent choice: PPO VS DQN (third) -> RULE
        self.frame([pygame.K_DOWN, pygame.K_DOWN, pygame.K_RETURN,
                    pygame.K_DOWN, pygame.K_DOWN, pygame.K_RETURN, pygame.K_RETURN], dt=0)
        screen = self.app.screen
        self.assertIsInstance(screen, CompareScreen)
        self.assertEqual(screen.session.seed, 11)
        self.assertEqual(screen.session.opponents, "rule")
        self.assertEqual([screen.side_name(0), screen.side_name(1)], ["PPO", "DQN"])
        self.assertEqual(screen.canvas.get_size(), self.app_compare_size())

    def app_compare_size(self):
        from ui.config import COMPARE_CANVAS_SIZE
        return COMPARE_CANVAS_SIZE

    def test_both_sides_tick_together_and_score_once(self):
        screen = self.short_game(max_steps=5)
        self.frame(dt=250)
        self.assertEqual([s.cur["steps"] for s in screen.session.sides], [1, 1])
        self.finish(screen)
        self.assertEqual([s.counts["timeout"] for s in screen.scores], [1, 1])
        self.assertEqual(screen.score_text(0), "W 0 L 0 D 0 T 1")
        for _ in range(5):
            self.frame(dt=250)
        self.assertEqual(screen.scores[0].games, 1)
        self.frame([pygame.K_r])  # a replay is not counted again
        self.skip_ready()
        self.finish(screen)
        self.assertEqual([s.games for s in screen.scores], [1, 1])
        self.frame([pygame.K_n])  # the next game is
        self.assertEqual(screen.session.seed, 2)  # --seed given: the next seed
        self.skip_ready()
        self.finish(screen)
        self.assertEqual([s.games for s in screen.scores], [2, 2])

    def test_an_ended_side_waits_for_the_other(self):
        for seed in range(30):
            screen = self.short_game(max_steps=120, seed=seed, policies=(Walker, Waiter))
            self.finish(screen, limit=400)
            walker, waiter = screen.session.sides
            if walker.cur["steps"] < waiter.cur["steps"]:
                break
        else:
            self.skipTest("no seed where the walker ends first")
        self.assertEqual(waiter.result, "timeout")
        self.assertEqual(screen.scores[0].counts[walker.result], 1)
        self.assertEqual(screen.scores[1].counts["timeout"], 1)

    def test_pause_freezes_both(self):
        screen = self.short_game(max_steps=50)
        self.frame([pygame.K_ESCAPE])
        self.assertTrue(screen.paused)
        for _ in range(5):
            self.frame(dt=250)
        self.assertEqual([s.cur["steps"] for s in screen.session.sides], [0, 0])
        self.frame([pygame.K_ESCAPE])
        self.frame(dt=250)
        self.assertEqual([s.cur["steps"] for s in screen.session.sides], [1, 1])

    def test_speed_and_danger_keys(self):
        from ui.config import TICK_MS
        screen = self.short_game(max_steps=50, policies=(Walker, Walker))
        self.frame([pygame.K_4])
        self.assertEqual(screen.clock.tick_ms, TICK_MS // 4)
        self.frame([pygame.K_d])
        self.assertTrue(screen.show_danger)
        for _ in range(20):
            self.frame(dt=100)  # draws the overlay on both arenas every frame

    def test_result_menu_back_to_start(self):
        from ui.screens import StartScreen
        screen = self.short_game(max_steps=3)
        self.finish(screen)
        self.frame([pygame.K_ESCAPE])
        self.assertIsInstance(self.app.screen, StartScreen)

    def test_texts(self):
        screen = self.short_game(max_steps=3)
        self.assertEqual(screen.info_text(0), "TICK 0  BOTS LEFT 3")
        self.assertIn("SEED 1", screen.footer_text())
        self.assertIn("3 RANDOM BOTS", screen.footer_text())


@unittest.skipIf(pygame is None, NO_PYGAME)
class TestWindowAndArguments(unittest.TestCase):
    def test_window_sizes(self):
        from ui.app import window_size
        from ui.config import COMPARE_CANVAS_SIZE, WINDOW_SIZE
        self.assertEqual(window_size(False), WINDOW_SIZE)
        self.assertEqual(window_size(True, 2), tuple(2 * v for v in COMPARE_CANVAS_SIZE))

    def test_present_letterboxes_by_whole_factors(self):
        from ui.app import present
        canvas = pygame.Surface((10, 5))
        canvas.fill((255, 0, 0))
        window = pygame.Surface((35, 20))
        present(canvas, window)
        # factor 3 (30 x 15), centred: 2 px left, 2 px top stay black
        self.assertEqual(tuple(window.get_at((1, 1)))[:3], (0, 0, 0))
        self.assertEqual(tuple(window.get_at((2, 2)))[:3], (255, 0, 0))
        self.assertEqual(tuple(window.get_at((31, 16)))[:3], (255, 0, 0))
        self.assertEqual(tuple(window.get_at((33, 18)))[:3], (0, 0, 0))

    def test_arguments(self):
        from ui.app import parse_args
        args = parse_args(["--agent", "a", "--agent2", "b", "--scale", "2"])
        self.assertEqual((args.agent, args.agent2, args.scale), ("a", "b", 2))
        self.assertEqual(parse_args([]).scale, 3)
        for bad in (["--agent2", "b"], ["--scale", "0"], ["--scale", "7"]):
            with self.subTest(bad=bad), self.assertRaises(SystemExit):
                parse_args(bad)

    def test_agent2_needs_agent(self):
        from ui.app import App
        with self.assertRaises(ValueError):
            App(pygame.Surface((1, 1)), agent2=object())


class TestAgentChoice(CompareScreenCase):
    """Stage 4: choose PPO, DQN or both inside the window, and Tab between them."""

    def open_choice(self):
        from ui.screens import AgentChoiceScreen
        self.frame([pygame.K_DOWN, pygame.K_DOWN, pygame.K_RETURN], dt=0)
        self.assertIsInstance(self.app.screen, AgentChoiceScreen)
        return self.app.screen

    def test_choices(self):
        choice = self.open_choice()
        self.assertEqual(choice.menu.options, ["PPO", "DQN", "PPO VS DQN"])
        for _ in range(3):
            self.frame([pygame.K_DOWN])
            self.frame()  # every entry draws

    def test_each_choice_plays_its_agents(self):
        from ui.screens import CompareScreen, SpectatorScreen
        for index, (kind, policy) in enumerate(((SpectatorScreen, Walker),
                                                (SpectatorScreen, Waiter),
                                                (CompareScreen, None))):
            with self.subTest(index=index):
                self.setUp()
                self.open_choice()
                self.frame([pygame.K_DOWN] * index + [pygame.K_RETURN, pygame.K_RETURN])
                screen = self.app.screen
                self.assertIsInstance(screen, kind)
                self.assertEqual(screen.view, index)
                if policy is not None:
                    self.assertIsInstance(screen.session.agent.policy, policy)

    def test_escape_goes_back_one_step(self):
        from ui.screens import AgentChoiceScreen, SpectatorOpponentScreen, StartScreen
        self.open_choice()
        self.frame([pygame.K_DOWN, pygame.K_RETURN])
        self.assertIsInstance(self.app.screen, SpectatorOpponentScreen)
        self.frame([pygame.K_ESCAPE])
        self.assertIsInstance(self.app.screen, AgentChoiceScreen)
        self.assertEqual(self.app.screen.menu.index, 1)  # back on the agent it came from
        self.frame([pygame.K_ESCAPE])
        self.assertIsInstance(self.app.screen, StartScreen)

    def test_tab_cycles_on_the_same_game(self):
        from ui.screens import CompareScreen, SpectatorScreen
        self.open_choice()
        self.frame([pygame.K_RETURN, pygame.K_DOWN, pygame.K_RETURN])  # PPO vs NOISY10
        first = self.app.screen
        first.set_speed(2)
        self.frame([pygame.K_d])
        seen = []
        for _ in range(3):
            self.frame([pygame.K_TAB])
            screen = self.app.screen
            seen.append((type(screen), screen.view))
            self.assertEqual((screen.session.seed, screen.session.opponents),
                             (11, "noisy10"))
            self.assertEqual((screen.speed, screen.show_danger), (2, True))
        self.assertEqual(seen, [(SpectatorScreen, 1), (CompareScreen, 2), (SpectatorScreen, 0)])

    def test_change_agent_in_pause_and_result_menus(self):
        from ui.screens import CHANGE_AGENT, AgentChoiceScreen
        screen = self.short_game(max_steps=3)
        self.frame([pygame.K_ESCAPE])
        self.assertIn(CHANGE_AGENT, screen.pause_menu.options)
        self.frame([pygame.K_ESCAPE])
        self.finish(screen)
        options = screen.result_menu.options
        self.assertEqual(options, ["NEXT GAME", "RESTART", CHANGE_AGENT, "MENU"])
        self.frame([pygame.K_DOWN, pygame.K_DOWN, pygame.K_RETURN])
        self.assertIsInstance(self.app.screen, AgentChoiceScreen)

    def test_one_agent_has_no_choice(self):
        from ui.app import App
        from ui.screens import SpectatorOpponentScreen, spectator_views, with_agent_choice
        app = App(self.window, random.Random(0), agent=stub_agent(Waiter(), "DQN"))
        self.assertEqual([label for label, _ in spectator_views(app)], ["DQN"])
        self.assertEqual(with_agent_choice(app, ["A", "MENU"]), ["A", "MENU"])
        app.frame([key(pygame.K_DOWN), key(pygame.K_DOWN), key(pygame.K_RETURN)], 0)
        self.assertIsInstance(app.screen, SpectatorOpponentScreen)

    def test_same_algorithm_twice_gets_numbers(self):
        from ui.app import App
        from ui.screens import spectator_views
        app = App(self.window, agent=stub_agent(Waiter(), "PPO"),
                  agent2=stub_agent(Walker(), "MaskablePPO"))
        self.assertEqual([label for label, _ in spectator_views(app)],
                         ["PPO 1", "PPO 2", "PPO 1 VS PPO 2"])


class TestEvalGames(unittest.TestCase):
    """``--eval-game K`` (Task 30, stage 3): the report's evaluation games on screen."""

    @unittest.skipIf(gymnasium is None, NO_GYM)
    def test_constants_match_the_eval_protocol(self):
        from rl.eval_protocol import DEFAULT_GAMES
        from rl.seeds import EVAL_SEEDS, eval_seeds
        from ui.config import EVAL_FIRST_SEED, EVAL_GAMES
        self.assertEqual((EVAL_FIRST_SEED, EVAL_GAMES), (EVAL_SEEDS.start, DEFAULT_GAMES))
        self.assertEqual(eval_seeds(DEFAULT_GAMES),
                         range(EVAL_FIRST_SEED, EVAL_FIRST_SEED + EVAL_GAMES))

    def test_eval_game_index(self):
        from ui.config import eval_game
        self.assertEqual([eval_game(s) for s in (999_999, 1_000_000, 1_000_199, 1_000_200, 5)],
                         [None, 0, 199, None, None])

    @unittest.skipIf(pygame is None, NO_PYGAME)
    def test_argument(self):
        from ui.app import parse_args
        self.assertEqual(parse_args(["--eval-game", "17"]).seed, 1_000_017)
        self.assertEqual(parse_args(["--eval-game", "0"]).seed, 1_000_000)
        for bad in (["--eval-game", "200"], ["--eval-game", "-1"],
                    ["--eval-game", "3", "--seed", "4"]):
            with self.subTest(bad=bad), self.assertRaises(SystemExit):
                parse_args(bad)


class TestEvalGameTexts(CompareScreenCase):
    def test_compare_footer_names_the_eval_game(self):
        screen = self.short_game(seed=1_000_017)
        self.assertIn("SEED 1000017 (EVAL GAME 17)", screen.footer_text())
        self.assertNotIn("EVAL", self.short_game(seed=17).footer_text())

    def test_spectator_status_line_names_the_eval_game_and_fits(self):
        from ui.config import ARENA_W
        from ui.font import text_width
        from ui.screens import SpectatorScreen
        session = SpectatorSession(stub_agent(Waiter()), "random", 1_000_199, max_steps=3)
        screen = SpectatorScreen(self.app, session)
        screen.set_speed(4)
        for _ in range(99):
            screen.score.record("timeout")
        self.assertEqual(screen.status_text(), "W 0 L 0 D 0 T 99  EVAL GAME 199  4X")
        self.assertLessEqual(text_width(screen.status_text()) + 6, ARENA_W)


if __name__ == "__main__":
    unittest.main()
