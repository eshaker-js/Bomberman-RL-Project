"""The screens of the app. Each one handles events, updates and draws itself.

A screen talks to the app only through ``app.switch(screen)``,
``app.quit()``, ``app.new_seed()`` and ``app.sprites``.
"""

import pygame

from ui import palette as pal
from ui.clock import TickClock
from ui.config import (
    ARENA_H,
    ARENA_W,
    ARENA_X,
    ARENA_Y,
    CANVAS_H,
    CANVAS_SIZE,
    CANVAS_W,
    COMPARE_ARENA_X,
    COMPARE_ARENA_Y,
    COMPARE_CANVAS_SIZE,
    COMPARE_CANVAS_W,
    COMPARE_FOOTER_Y,
    COMPARE_HEADER_Y,
    COMPARE_INFO_Y,
    GAME_NAME,
    GO_MS,
    READY_MS,
    eval_game,
    TILE,
    TICK_MS,
)
from ui.font import draw_text, draw_text_centered, text_width
from ui.input import InputBuffer
from ui.menu import Menu
from ui.render import (
    OUTCOME_COLOR,
    OUTCOME_TEXT,
    draw_box,
    draw_dialog,
    draw_menu,
    draw_panel,
    draw_scene,
    frame_rect,
)
from ui.scene import initial_facings, scene, update_facings
from ui.session import MODE_BOTS, MODE_FREE, GameSession
from ui.spectator import CompareSession, Score, SpectatorSession

CONFIRM_KEYS = (pygame.K_RETURN, pygame.K_KP_ENTER)

START_FREE = "FREE WORLD"
START_BOTS = "PLAYER VS BOTS"
START_SPECTATOR = "AGENT SPECTATOR"

# Opponent choice for Player vs Bots: menu label -> (session opponents, description).
OPPONENT_CHOICES = {
    "RANDOM": ("random", "3 RANDOM BOTS"),
    "RULE": ("rule", "3 RULE BOTS"),
    "MIXED": ("mixed", "2 RULE + 1 RANDOM (SEAT 3)"),
}

# Opponent choice for the Agent Spectator (Task 20): menu label -> (opponents, description).
# TABLE is the training table of Task 16: 1 rule bot and 2 noisy10 bots in random seats.
SPECTATOR_CHOICES = {
    "RULE": ("rule", "3 RULE BOTS"),
    "NOISY10": ("noisy10", "3 NOISY10 BOTS"),
    "RANDOM": ("random", "3 RANDOM BOTS"),
    "TABLE": (["rule", "noisy10", "noisy10"], "1 RULE + 2 NOISY10"),
}
# Spectator speed keys: key -> ticks per TICK_MS (1x, 2x, 4x).
SPEED_KEYS = {pygame.K_1: 1, pygame.K_KP1: 1, pygame.K_2: 2, pygame.K_KP2: 2,
              pygame.K_4: 4, pygame.K_KP4: 4}
NEXT_GAME = "NEXT GAME"
# Danger map overlay (D key): cells a blast reaches, red when they burn on the
# agent's next action, orange later; stronger the sooner. Blocked moves get a white X.
DANGER_ALPHA = (70, 170)  # alpha at the lowest and the highest danger level
BLOCKED_DELTA = {"UP": (0, -1), "DOWN": (0, 1), "LEFT": (-1, 0), "RIGHT": (1, 0), "WAIT": (0, 0)}

CHANGE_AGENT = "CHANGE AGENT"  # Task 30: with two agents loaded, back to the agent choice
PAUSE_RESUME = "RESUME"
PAUSE_RESTART = "RESTART"
PAUSE_MENU = "MENU"


def menu_key(menu: Menu, key: int) -> bool:
    """Apply up/down to ``menu``. Return ``True`` if the key confirms the choice."""
    if key == pygame.K_UP:
        menu.move(-1)
    elif key == pygame.K_DOWN:
        menu.move(1)
    return key in CONFIRM_KEYS


def spectator_views(app) -> list:
    """The agent choices of the Agent Spectator (Task 30): ``[(label, [agents]), ...]``.

    One agent loaded: just it. Two (``--agent2``): each alone, then both
    side by side, for example PPO, DQN, PPO VS DQN.
    """
    if app.agent is None:
        return []
    if getattr(app, "agent2", None) is None:
        return [(app.agent.short_name or "AGENT", [app.agent])]
    first = app.agent.short_name or "AGENT 1"
    second = app.agent2.short_name or "AGENT 2"
    if first == second:  # e.g. two PPO runs
        first, second = f"{first} 1", f"{second} 2"
    return [(first, [app.agent]), (second, [app.agent2]),
            (f"{first} VS {second}", [app.agent, app.agent2])]


def spectator_screen(app, view: int, opponents, seed: int):
    """The screen that plays view ``view`` of ``spectator_views`` on ``seed``."""
    _, agents = spectator_views(app)[view]
    if len(agents) == 2:
        screen = CompareScreen(app, CompareSession(agents, opponents, seed))
    else:
        screen = SpectatorScreen(app, SpectatorSession(agents[0], opponents, seed))
    screen.view = view
    return screen


def with_agent_choice(app, options: list) -> list:
    """``options`` with CHANGE AGENT before MENU when two agents are loaded."""
    if getattr(app, "agent2", None) is None:
        return options
    index = options.index(PAUSE_MENU)
    return [*options[:index], CHANGE_AGENT, *options[index:]]


class Screen:
    def __init__(self, app) -> None:
        self.app = app

    def handle(self, event) -> None:
        pass

    def update(self, dt_ms: float) -> None:
        pass

    def draw(self, canvas) -> None:
        pass


class StartScreen(Screen):
    """Game name and the three modes. Esc quits."""

    def __init__(self, app) -> None:
        super().__init__(app)
        self.menu = Menu([START_FREE, START_BOTS, START_SPECTATOR])

    def handle(self, event) -> None:
        if event.type != pygame.KEYDOWN:
            return
        if event.key == pygame.K_ESCAPE:
            self.app.quit()
        elif menu_key(self.menu, event.key):
            self.choose(self.menu.selected)

    def choose(self, option: str) -> None:
        if option == START_FREE:
            self.app.switch(GameScreen(self.app, GameSession(MODE_FREE, self.app.new_seed())))
        elif option == START_BOTS:
            self.app.switch(OpponentScreen(self.app))
        elif self.app.agent is not None and getattr(self.app, "agent2", None) is not None:
            self.app.switch(AgentChoiceScreen(self.app))  # Task 30: PPO, DQN or both
        elif self.app.agent is not None:
            self.app.switch(SpectatorOpponentScreen(self.app))
        else:
            self.app.switch(NotReadyScreen(self.app))

    def draw(self, canvas) -> None:
        canvas.fill(pal.rgb(pal.BLACK))
        cx = CANVAS_W // 2
        draw_text_centered(canvas, GAME_NAME, cx, 28, pal.YELLOW, scale=3)
        sprites = self.app.sprites
        for i in range(4):
            x = cx - 46 + i * 24
            canvas.blit(sprites.get(("char", i, "down", 0)), (x, 60))
        draw_menu(canvas, self.menu, cx, 104, spacing=14)
        draw_text_centered(canvas, "ARROWS + ENTER    ESC QUIT", cx, CANVAS_H - 16, pal.DARK_GREY)


class NotReadyScreen(Screen):
    """The Agent Spectator without an agent: the window was started without ``--agent``."""

    def __init__(self, app) -> None:
        super().__init__(app)
        self.menu = Menu(["BACK"])

    def handle(self, event) -> None:
        if event.type == pygame.KEYDOWN and (
            event.key == pygame.K_ESCAPE or menu_key(self.menu, event.key)
        ):
            self.app.switch(StartScreen(self.app))

    def draw(self, canvas) -> None:
        canvas.fill(pal.rgb(pal.BLACK))
        cx = CANVAS_W // 2
        draw_text_centered(canvas, START_SPECTATOR, cx, 40, pal.LIGHT_GREY, scale=2)
        draw_text_centered(canvas, "NO AGENT LOADED", cx, 66, pal.RED, scale=2)
        draw_text_centered(canvas, "START THE GAME WITH", cx, 94, pal.WHITE)
        draw_text_centered(canvas, "PYTHON -M UI --AGENT <RUN FOLDER>", cx, 104, pal.YELLOW)
        draw_menu(canvas, self.menu, cx, 130)


class OpponentScreen(Screen):
    """Choose the three bots for Player vs Bots. Esc goes back."""

    def __init__(self, app) -> None:
        super().__init__(app)
        self.menu = Menu(list(OPPONENT_CHOICES))

    def handle(self, event) -> None:
        if event.type != pygame.KEYDOWN:
            return
        if event.key == pygame.K_ESCAPE:
            self.app.switch(StartScreen(self.app))
        elif menu_key(self.menu, event.key):
            opponents, _ = OPPONENT_CHOICES[self.menu.selected]
            session = GameSession(MODE_BOTS, self.app.new_seed(), opponents)
            self.app.switch(GameScreen(self.app, session))

    def draw(self, canvas) -> None:
        canvas.fill(pal.rgb(pal.BLACK))
        cx = CANVAS_W // 2
        draw_text_centered(canvas, START_BOTS, cx, 28, pal.YELLOW, scale=2)
        draw_text_centered(canvas, "CHOOSE OPPONENTS", cx, 52, pal.LIGHT_GREY)
        draw_menu(canvas, self.menu, cx, 80, spacing=14)
        _, description = OPPONENT_CHOICES[self.menu.selected]
        draw_text_centered(canvas, description, cx, 132, pal.WHITE)
        draw_text_centered(canvas, "ARROWS + ENTER    ESC BACK", cx, CANVAS_H - 16, pal.DARK_GREY)


class GameScreen(Screen):
    """One running game: READY/GO, then one tick every ``TICK_MS``.

    The human's action for a tick is whatever ``InputBuffer`` holds when the
    tick is due. The screen never changes the game except through
    ``session.advance``. Between ticks it draws ``scene(prev, cur, t)`` with
    ``t`` the clock's progress, so each tick's animation ends exactly on the
    new state. After the final tick it lets that animation finish, then
    stops (``finished``) and shows the result dialog.

    Esc pauses (clock and countdown frozen) with resume, restart (same seed)
    and back to the menu. On the result dialog Esc goes back to the menu.
    """

    def __init__(self, app, session: GameSession) -> None:
        super().__init__(app)
        self.session = session
        self.input = InputBuffer()
        self.clock = TickClock()
        self.start()

    def start(self) -> None:
        """(Re)start the countdown and the clock for the session's current state."""
        self.ready_ms = READY_MS
        self.clock.reset()
        self.input.clear()
        self.facings = initial_facings(self.session.cur)
        self.finished = False
        self.pause_menu: Menu | None = None
        self.result_menu = Menu([PAUSE_RESTART, PAUSE_MENU])

    @property
    def paused(self) -> bool:
        return self.pause_menu is not None

    def restart(self) -> None:
        """Same seed, same crates, same bot seeds: the game from the start."""
        self.session.restart()
        self.start()

    def back_to_menu(self) -> None:
        self.app.switch(StartScreen(self.app))

    def handle(self, event) -> None:
        if event.type == pygame.KEYDOWN:
            if self.finished:
                self._handle_result_key(event.key)
            elif self.paused:
                self._handle_pause_key(event.key)
            elif event.key == pygame.K_ESCAPE:
                self.pause_menu = Menu([PAUSE_RESUME, PAUSE_RESTART, PAUSE_MENU])
            else:
                self.input.key_down(event.key)
        elif event.type == pygame.KEYUP:
            self.input.key_up(event.key)
        elif event.type == pygame.WINDOWFOCUSLOST:
            self.input.release_all()

    def _handle_pause_key(self, key: int) -> None:
        if key == pygame.K_ESCAPE:
            self.pause_menu = None
        elif menu_key(self.pause_menu, key):
            choice = self.pause_menu.selected
            self.pause_menu = None
            if choice == PAUSE_RESTART:
                self.restart()
            elif choice == PAUSE_MENU:
                self.back_to_menu()

    def _handle_result_key(self, key: int) -> None:
        if key == pygame.K_ESCAPE:
            self.back_to_menu()
        elif menu_key(self.result_menu, key):
            if self.result_menu.selected == PAUSE_RESTART:
                self.restart()
            else:
                self.back_to_menu()

    def update(self, dt_ms: float) -> None:
        if self.paused:
            return
        if self.ready_ms > 0:
            self.ready_ms -= dt_ms
            return
        if self.finished:
            return
        if self.session.over:
            # The final tick's animation is still playing; stop when it ends.
            if self.clock.update(dt_ms):
                self.clock.finish()
                self.finished = True
            return
        if self.clock.update(dt_ms):
            prev = self.session.cur
            cur = self.session.advance(self.input.consume())
            self.facings = update_facings(self.facings, prev, cur)

    def draw(self, canvas) -> None:
        canvas.fill(pal.rgb(pal.BLACK))
        state = self.session.cur
        items = scene(self.session.prev, state, self.clock.progress, self.facings)
        draw_scene(canvas, self.app.sprites, items)
        draw_panel(canvas, self.app.sprites, self.session, state)
        if self.ready_ms > 0 and not self.paused:
            text = "GO!" if self.ready_ms <= GO_MS else "READY..."
            color = pal.GREEN if self.ready_ms <= GO_MS else pal.YELLOW
            draw_box(canvas, [(text, color, 2)], ARENA_X + ARENA_W // 2, ARENA_Y + ARENA_H // 2)
        center = (ARENA_X + ARENA_W // 2, ARENA_Y + ARENA_H // 2)
        if self.paused:
            draw_dialog(canvas, "PAUSED", pal.WHITE, self.pause_menu, *center)
        elif self.finished:
            outcome = state["outcome"]
            draw_dialog(canvas, OUTCOME_TEXT[outcome], OUTCOME_COLOR[outcome],
                        self.result_menu, *center)


class AgentChoiceScreen(Screen):
    """With two agents loaded (Task 30): watch the first, the second, or both side by side.

    Opens the opponent choice for the chosen view. Esc goes back to the start.
    """

    def __init__(self, app, view: int = 0) -> None:
        super().__init__(app)
        self.views = spectator_views(app)
        self.menu = Menu([label for label, _ in self.views])
        self.menu.index = view

    def handle(self, event) -> None:
        if event.type != pygame.KEYDOWN:
            return
        if event.key == pygame.K_ESCAPE:
            self.app.switch(StartScreen(self.app))
        elif menu_key(self.menu, event.key):
            self.app.switch(SpectatorOpponentScreen(self.app, self.menu.index))

    def draw(self, canvas) -> None:
        canvas.fill(pal.rgb(pal.BLACK))
        cx = CANVAS_W // 2
        draw_text_centered(canvas, START_SPECTATOR, cx, 28, pal.YELLOW, scale=2)
        draw_text_centered(canvas, "CHOOSE AGENT", cx, 52, pal.LIGHT_GREY)
        draw_menu(canvas, self.menu, cx, 76, spacing=14)
        _, agents = self.views[self.menu.index]
        text = ("SAME GAME, SIDE BY SIDE" if len(agents) == 2
                else f"{agents[0].algorithm or 'AGENT'}: {agents[0].run.name}"[:60])
        draw_text_centered(canvas, text, cx, 130, pal.WHITE)
        draw_text_centered(canvas, "IN GAME: TAB SWITCHES AGENT, SAME GAME", cx, CANVAS_H - 28,
                           pal.DARK_GREY)
        draw_text_centered(canvas, "ARROWS + ENTER    ESC BACK", cx, CANVAS_H - 16, pal.DARK_GREY)


class SpectatorOpponentScreen(Screen):
    """Choose the three bots the agent plays against. Esc goes back.

    ``view`` (Task 30) is which ``spectator_views`` entry plays: the one
    agent, or with two loaded the first, the second or both side by side.
    """

    def __init__(self, app, view: int = 0) -> None:
        super().__init__(app)
        self.view = view
        self.menu = Menu(list(SPECTATOR_CHOICES))

    def handle(self, event) -> None:
        if event.type != pygame.KEYDOWN:
            return
        if event.key == pygame.K_ESCAPE:
            if getattr(self.app, "agent2", None) is not None:
                self.app.switch(AgentChoiceScreen(self.app, self.view))
            else:
                self.app.switch(StartScreen(self.app))
        elif menu_key(self.menu, event.key):
            opponents, _ = SPECTATOR_CHOICES[self.menu.selected]
            self.app.switch(spectator_screen(self.app, self.view, opponents,
                                             self.app.spectator_seed()))

    def draw(self, canvas) -> None:
        canvas.fill(pal.rgb(pal.BLACK))
        cx = CANVAS_W // 2
        draw_text_centered(canvas, START_SPECTATOR, cx, 28, pal.YELLOW, scale=2)
        draw_text_centered(canvas, "CHOOSE OPPONENTS", cx, 52, pal.LIGHT_GREY)
        draw_menu(canvas, self.menu, cx, 76, spacing=14)
        _, description = SPECTATOR_CHOICES[self.menu.selected]
        draw_text_centered(canvas, description, cx, 140, pal.WHITE)
        draw_text_centered(canvas, "IN GAME: 1 2 4 SPEED   N NEXT   D DANGER MAP   ESC PAUSE", cx,
                           CANVAS_H - 28, pal.DARK_GREY)
        draw_text_centered(canvas, "ARROWS + ENTER    ESC BACK", cx, CANVAS_H - 16, pal.DARK_GREY)


class SpectatorScreen(GameScreen):
    """The agent plays by itself, one game after another (Task 20).

    Same flow and animation as ``GameScreen`` (READY/GO, pause, result
    dialog), but no key controls the agent. Extra keys: 1, 2, 4 set the
    speed (ticks every ``TICK_MS``, half or a quarter of it), N starts the
    next game, D shows or hides the agent's danger map and the moves its
    safety filter blocks (``SpectatorSession.overlay``). The pause and result menus also offer the next game. The
    score of this sitting is shown over the top wall; each game counts once,
    a replay (restart) of a finished game does not count again.
    """

    def __init__(self, app, session: SpectatorSession) -> None:
        self.score = Score()
        self.speed = 1
        self.counted = False
        self.show_danger = False
        super().__init__(app, session)

    def start(self) -> None:
        super().start()
        self.result_menu = Menu(with_agent_choice(self.app, [NEXT_GAME, PAUSE_RESTART, PAUSE_MENU]))
        self.set_speed(self.speed)

    def set_speed(self, speed: int) -> None:
        self.speed = speed
        self.clock.tick_ms = TICK_MS // speed

    view = 0  # Task 30: which spectator_views entry this screen plays

    def switch_view(self) -> None:
        """Tab (Task 30): the next agent view (PPO, DQN, both) on the same game, from the start."""
        views = spectator_views(self.app)
        if len(views) < 2:
            return
        screen = spectator_screen(self.app, (self.view + 1) % len(views),
                                  self.session.opponents, self.session.seed)
        screen.set_speed(self.speed)
        screen.show_danger = self.show_danger
        self.app.switch(screen)

    def change_agent(self) -> None:
        self.app.switch(AgentChoiceScreen(self.app, self.view))

    def next_game(self) -> None:
        self.session.new_game(self.app.spectator_seed(self.session.seed))
        self.counted = False
        self.start()

    def handle(self, event) -> None:
        if event.type != pygame.KEYDOWN:
            return  # nobody controls the agent: key-ups and focus don't matter
        key = event.key
        if key == pygame.K_d:
            self.show_danger = not self.show_danger
        elif key == pygame.K_TAB and not self.paused:
            self.switch_view()
        elif key in SPEED_KEYS and not self.paused:
            self.set_speed(SPEED_KEYS[key])
        elif self.finished:
            self._handle_result_key(key)
        elif self.paused:
            self._handle_pause_key(key)
        elif key == pygame.K_ESCAPE:
            self.pause_menu = Menu(with_agent_choice(
                self.app, [PAUSE_RESUME, PAUSE_RESTART, NEXT_GAME, PAUSE_MENU]))
        elif key == pygame.K_n:
            self.next_game()

    def _handle_pause_key(self, key: int) -> None:
        if key == pygame.K_ESCAPE:
            self.pause_menu = None
        elif menu_key(self.pause_menu, key):
            choice = self.pause_menu.selected
            self.pause_menu = None
            if choice == PAUSE_RESTART:
                self.restart()
            elif choice == NEXT_GAME:
                self.next_game()
            elif choice == CHANGE_AGENT:
                self.change_agent()
            elif choice == PAUSE_MENU:
                self.back_to_menu()

    def _handle_result_key(self, key: int) -> None:
        if key == pygame.K_ESCAPE:
            self.back_to_menu()
        elif key == pygame.K_n:
            self.next_game()
        elif menu_key(self.result_menu, key):
            choice = self.result_menu.selected
            if choice == NEXT_GAME:
                self.next_game()
            elif choice == PAUSE_RESTART:
                self.restart()
            elif choice == CHANGE_AGENT:
                self.change_agent()
            else:
                self.back_to_menu()

    def update(self, dt_ms: float) -> None:
        super().update(dt_ms)
        if self.finished and not self.counted:
            self.score.record(self.session.result)
            self.counted = True

    def draw(self, canvas) -> None:
        canvas.fill(pal.rgb(pal.BLACK))
        session = self.session
        state = session.cur
        items = scene(session.prev, state, self.clock.progress, self.facings)
        draw_scene(canvas, self.app.sprites, items)
        if self.show_danger:
            self.draw_overlay(canvas)
        # The engine has no step limit; a spectator timeout gets the same banner.
        timeout = session.result == "timeout"
        draw_panel(canvas, self.app.sprites, session,
                   {**state, "outcome": "timeout"} if timeout else state)
        self.draw_status(canvas)
        if self.ready_ms > 0 and not self.paused:
            text = "GO!" if self.ready_ms <= GO_MS else "READY..."
            color = pal.GREEN if self.ready_ms <= GO_MS else pal.YELLOW
            draw_box(canvas, [(text, color, 2)], ARENA_X + ARENA_W // 2, ARENA_Y + ARENA_H // 2)
        center = (ARENA_X + ARENA_W // 2, ARENA_Y + ARENA_H // 2)
        if self.paused:
            draw_dialog(canvas, "PAUSED", pal.WHITE, self.pause_menu, *center)
        elif self.finished:
            draw_dialog(canvas, OUTCOME_TEXT[session.result], OUTCOME_COLOR[session.result],
                        self.result_menu, *center)

    def status_text(self) -> str:
        """The line over the top wall: the score of this sitting and the speed.

        On one of the report's evaluation games (Task 30) the score is
        shortened to W/L/D/T to make room for the game's number.
        """
        index = eval_game(self.session.seed)
        if index is None:
            return f"{self.score.text()}  {self.speed}X"
        c = self.score.counts
        return (f"W {c['win']} L {c['loss']} D {c['draw']} T {c['timeout']}  "
                f"EVAL GAME {index}  {self.speed}X")

    def draw_status(self, canvas) -> None:
        text = self.status_text()
        width = text_width(text) + 6
        x = ARENA_X + (ARENA_W - width) // 2
        frame_rect(canvas, (x, ARENA_Y + 3, width, 10), pal.BLACK, pal.DARK_GREY)
        draw_text(canvas, text, x + 3, ARENA_Y + 5, pal.WHITE)

    def overlay_text(self, overlay) -> str:
        """The line over the bottom wall: the agent's last move and what it may do with a bomb."""
        return overlay_text(overlay)

    def draw_overlay(self, canvas) -> None:
        """Danger map tint, a white X on every cell the filter keeps the agent from, and a text line."""
        draw_agent_overlay(canvas, self.session)


def overlay_text(overlay) -> str:
    """The line over the bottom wall: the agent's last move and what it may do with a bomb."""
    last = f"LAST MOVE {overlay.last}" if overlay.last else "LAST MOVE -"
    if overlay.blocked is None:
        bomb = "BOMB SAFE" if overlay.bomb_escape else "BOMB UNSAFE"
        return f"{last}   {bomb}   NO FILTER"
    if overlay.forced_bomb:
        return f"{last}   TRAP: BOMB FORCED"
    return f"{last}   {'BOMB BLOCKED' if 'BOMB' in overlay.blocked else 'BOMB OK'}"


def draw_agent_overlay(canvas, session: SpectatorSession) -> None:
    """The D-key overlay of ``session`` on an arena drawn at ``ARENA_X``, ``ARENA_Y``.

    Danger map tint, a white X on every cell the filter keeps the agent
    from, and a text line over the bottom wall (``SpectatorSession.overlay``).
    """
    overlay = session.overlay()
    tint = pygame.Surface((TILE, TILE), pygame.SRCALPHA)
    low, high = DANGER_ALPHA
    for (x, y), level in overlay.danger.items():
        color = pal.RED if level >= 1.0 else pal.ORANGE
        tint.fill((*pal.rgb(color), round(low + (high - low) * level)))
        canvas.blit(tint, (ARENA_X + x * TILE, ARENA_Y + y * TILE))
    if overlay.agent is not None and overlay.blocked:
        white = pal.rgb(pal.WHITE)
        for name in overlay.blocked:
            if name not in BLOCKED_DELTA:
                continue
            dx, dy = BLOCKED_DELTA[name]
            left = ARENA_X + (overlay.agent[0] + dx) * TILE + 3
            top = ARENA_Y + (overlay.agent[1] + dy) * TILE + 3
            size = TILE - 7
            pygame.draw.line(canvas, white, (left, top), (left + size, top + size), 2)
            pygame.draw.line(canvas, white, (left, top + size), (left + size, top), 2)
    text = overlay_text(overlay)
    width = text_width(text) + 6
    x = ARENA_X + (ARENA_W - width) // 2
    y = ARENA_Y + ARENA_H - 13
    frame_rect(canvas, (x, y, width, 10), pal.BLACK, pal.DARK_GREY)
    draw_text(canvas, text, x + 3, y + 2, pal.WHITE)


def opponents_text(opponents) -> str:
    """``"3 RULE BOTS"`` or, for a table, its menu description."""
    for choice, description in SPECTATOR_CHOICES.values():
        if choice == opponents:
            return description
    return f"3 {str(opponents).upper()} BOTS"


class CompareScreen(Screen):
    """Two agents play the same game side by side (Task 30).

    Both arenas run on one clock: every tick each side that is still
    playing advances once (``CompareSession.advance``), so the two games
    can be compared move for move. A side that has ended keeps showing its
    last state and its result. When both have ended the result dialog
    offers the next game, a replay of this one and the menu, and each
    side's score of this sitting counts the game once.

    Keys as in the Agent Spectator: 1, 2, 4 speed, N next game, R replay,
    D the danger map and filter on both arenas, Esc pause. The screen draws
    onto its own wider canvas (``canvas``, ``COMPARE_CANVAS_SIZE``); each
    arena is drawn by the ordinary scene code on a spectator-sized board
    and copied into place.
    """

    def __init__(self, app, session: CompareSession) -> None:
        super().__init__(app)
        self.session = session
        self.clock = TickClock()
        self.scores = [Score() for _ in session.sides]
        self.speed = 1
        self.show_danger = False
        self.canvas = pygame.Surface(COMPARE_CANVAS_SIZE)
        self.board = pygame.Surface(CANVAS_SIZE)
        self.start()

    def start(self) -> None:
        """(Re)start the countdown and the clock for the session's current games."""
        self.ready_ms = READY_MS
        self.clock.reset()
        self.facings = [initial_facings(side.cur) for side in self.session.sides]
        self.done = [False] * len(self.session.sides)  # side over and its last tick drawn
        self.finished = False
        self.counted = False
        self.pause_menu: Menu | None = None
        self.result_menu = Menu(with_agent_choice(self.app, [NEXT_GAME, PAUSE_RESTART, PAUSE_MENU]))
        self.set_speed(self.speed)

    @property
    def paused(self) -> bool:
        return self.pause_menu is not None

    def set_speed(self, speed: int) -> None:
        self.speed = speed
        self.clock.tick_ms = TICK_MS // speed

    def restart(self) -> None:
        """Both games again from the start; the replay is not counted again."""
        counted = self.counted
        self.session.restart()
        self.start()
        self.counted = counted

    view = 0  # Task 30: which spectator_views entry this screen plays

    def switch_view(self) -> None:
        """Tab (Task 30): the next agent view (PPO, DQN, both) on the same game, from the start."""
        views = spectator_views(self.app)
        if len(views) < 2:
            return
        screen = spectator_screen(self.app, (self.view + 1) % len(views),
                                  self.session.opponents, self.session.seed)
        screen.set_speed(self.speed)
        screen.show_danger = self.show_danger
        self.app.switch(screen)

    def change_agent(self) -> None:
        self.app.switch(AgentChoiceScreen(self.app, self.view))

    def next_game(self) -> None:
        self.session.new_game(self.app.spectator_seed(self.session.seed))
        self.start()

    def back_to_menu(self) -> None:
        self.app.switch(StartScreen(self.app))

    def handle(self, event) -> None:
        if event.type != pygame.KEYDOWN:
            return
        key = event.key
        if key == pygame.K_d:
            self.show_danger = not self.show_danger
        elif key == pygame.K_TAB and not self.paused:
            self.switch_view()
        elif key in SPEED_KEYS and not self.paused:
            self.set_speed(SPEED_KEYS[key])
        elif self.finished:
            self._handle_result_key(key)
        elif self.paused:
            self._handle_pause_key(key)
        elif key == pygame.K_ESCAPE:
            self.pause_menu = Menu(with_agent_choice(
                self.app, [PAUSE_RESUME, PAUSE_RESTART, NEXT_GAME, PAUSE_MENU]))
        elif key == pygame.K_n:
            self.next_game()
        elif key == pygame.K_r:
            self.restart()

    def _handle_pause_key(self, key: int) -> None:
        if key == pygame.K_ESCAPE:
            self.pause_menu = None
        elif menu_key(self.pause_menu, key):
            choice = self.pause_menu.selected
            self.pause_menu = None
            if choice == PAUSE_RESTART:
                self.restart()
            elif choice == NEXT_GAME:
                self.next_game()
            elif choice == CHANGE_AGENT:
                self.change_agent()
            elif choice == PAUSE_MENU:
                self.back_to_menu()

    def _handle_result_key(self, key: int) -> None:
        if key == pygame.K_ESCAPE:
            self.back_to_menu()
        elif key == pygame.K_n:
            self.next_game()
        elif key == pygame.K_r:
            self.restart()
        elif menu_key(self.result_menu, key):
            choice = self.result_menu.selected
            if choice == NEXT_GAME:
                self.next_game()
            elif choice == PAUSE_RESTART:
                self.restart()
            elif choice == CHANGE_AGENT:
                self.change_agent()
            else:
                self.back_to_menu()

    def update(self, dt_ms: float) -> None:
        if self.paused:
            return
        if self.ready_ms > 0:
            self.ready_ms -= dt_ms
            return
        if self.finished:
            return
        if not self.clock.update(dt_ms):
            return
        # A side that ended on the previous tick has now shown that tick's
        # animation in full: from here on it is drawn still (``done``).
        for index, side in enumerate(self.session.sides):
            if side.over:
                self.done[index] = True
            else:
                prev = side.cur
                cur = side.advance()
                self.facings[index] = update_facings(self.facings[index], prev, cur)
        if all(self.done):
            self.clock.finish()
            self.finished = True
            if not self.counted:
                for score, result in zip(self.scores, self.session.results):
                    score.record(result)
                self.counted = True

    def side_name(self, index: int) -> str:
        """``"PPO"`` / ``"DQN"``, or ``"AGENT 1"`` / ``"AGENT 2"`` when the algorithm is unknown."""
        return self.session.sides[index].agent.short_name or f"AGENT {index + 1}"

    def score_text(self, index: int) -> str:
        """Compact score of one side, for example ``"W 7 L 1 D 0 T 2"``."""
        c = self.scores[index].counts
        return f"W {c['win']} L {c['loss']} D {c['draw']} T {c['timeout']}"

    def info_text(self, index: int) -> str:
        """The line under an arena: tick, bots still alive, and whether the agent died."""
        state = self.session.sides[index].cur
        bots = sum(1 for c in state["characters"] if c["id"] != 0 and not c["dead"])
        agent_dead = state["characters"][0]["dead"]
        return f"TICK {state['steps']}  BOTS LEFT {bots}" + ("  AGENT DEAD" if agent_dead else "")

    def footer_text(self) -> str:
        """Seed (and which report evaluation game it is), opponents and speed."""
        seed = self.session.seed
        index = eval_game(seed)
        game = f"SEED {seed}" if index is None else f"SEED {seed} (EVAL GAME {index})"
        return f"{game}   {opponents_text(self.session.opponents)}   {self.speed}X"

    def draw(self, canvas) -> None:
        canvas.fill(pal.rgb(pal.BLACK))
        sprites = self.app.sprites
        for index, side in enumerate(self.session.sides):
            board = self.board
            board.fill(pal.rgb(pal.BLACK))
            t = 1.0 if self.done[index] else self.clock.progress
            draw_scene(board, sprites, scene(side.prev, side.cur, t, self.facings[index]))
            if self.show_danger:
                draw_agent_overlay(board, side)
            ox = COMPARE_ARENA_X[index]
            canvas.blit(board, (ox - 2, COMPARE_ARENA_Y - 2),
                        (ARENA_X - 2, ARENA_Y - 2, ARENA_W + 4, ARENA_H + 4))
            draw_text(canvas, self.side_name(index), ox, COMPARE_HEADER_Y, pal.YELLOW, scale=2)
            score = self.score_text(index)
            draw_text(canvas, score, ox + ARENA_W - text_width(score), COMPARE_HEADER_Y + 3,
                      pal.WHITE)
            draw_text(canvas, self.info_text(index), ox, COMPARE_INFO_Y, pal.LIGHT_GREY)
            result = side.result
            if result is not None and self.done[index] and not self.paused:
                draw_box(canvas, [(OUTCOME_TEXT[result], OUTCOME_COLOR[result], 2)],
                         ox + ARENA_W // 2, COMPARE_ARENA_Y + ARENA_H // 2)
        draw_text_centered(canvas, self.footer_text(), COMPARE_CANVAS_W // 2, COMPARE_FOOTER_Y,
                           pal.DARK_GREY)
        center = (COMPARE_CANVAS_W // 2, COMPARE_ARENA_Y + ARENA_H // 2)
        if self.ready_ms > 0 and not self.paused:
            text = "GO!" if self.ready_ms <= GO_MS else "READY..."
            color = pal.GREEN if self.ready_ms <= GO_MS else pal.YELLOW
            draw_box(canvas, [(text, color, 2)], *center)
        if self.paused:
            draw_dialog(canvas, "PAUSED", pal.WHITE, self.pause_menu, *center)
        elif self.finished:
            draw_dialog(canvas, "GAME OVER", pal.WHITE, self.result_menu, *center)
