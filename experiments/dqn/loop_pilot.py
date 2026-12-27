"""Experiment 4. Run python -m experiments.dqn.loop_pilot from the repository root."""

import csv
import hashlib
import json
import shutil
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import numpy as np

from agents.match import bot_seed
from experiments.dqn import adaptive_epsilon as adaptive
from experiments.dqn import epsilon_pilot as pilot
from game.environment import NPC_IDS
from rl.evaluate_agent import evaluate_seeds
from rl.observation import GATE_OPEN, ME, OPPONENTS
from rl.run_logging import dependency_versions, git_info, new_run_dir, utc_now, write_json


ADAPTIVE = Path("docs/figures/data/dqn_diagnostics/03_adaptive")
ESCAPE_SEED = 220051
WINDOW, THRESHOLD = 20, 5
POLICIES = {"A": (0.0, "random"), "B": (0.0, "second"), "C": (0.10, "second")}


class Detector:
    def __init__(self):
        self.history = deque(maxlen=WINDOW)
        # IDs are local to an episode. Only the rolling deque can trigger an escape.
        self.ids = {}
        self.trace = []

    def observe(self, obs, mask):
        if adaptive.in_combat(obs):
            return None
        key = (obs.tobytes(), mask.tobytes())
        sid = self.ids.setdefault(key, len(self.ids))
        self.trace.append(sid)
        self.history.append((sid, int(obs[ME].argmax())))
        hits = [i for i, (s, _) in enumerate(self.history) if s == sid]
        if len(hits) < THRESHOLD:
            return None
        positions = {pos for _, pos in list(self.history)[hits[0]:]}
        return dict(state_id=sid, stationary=len(positions) == 1, occurrences=len(hits),
                    span=len(self.history) - 1 - hits[0])


def choose(q, mask, mode, rng):
    # Original masked argmax resolves equal values by lowest action index.
    ranked = sorted(np.flatnonzero(mask).tolist(), key=lambda i: (-float(q[i]), i))
    best = ranked[0]
    if len(ranked) == 1:
        return dict(greedy=best, second=None, escape=None, second_gap=None, escape_gap=None)
    second = ranked[1]
    action = second if mode == "second" else int(rng.choice(ranked[1:]))
    return dict(greedy=best, second=second, escape=action,
                second_gap=float(q[best]) - float(q[second]),
                escape_gap=float(q[best]) - float(q[action]))


class LoopPolicy(adaptive.AdaptivePolicy):
    def __init__(self, greedy, env, seed, name):
        super().__init__(greedy, env, seed, "B")
        self.after, self.mode = POLICIES[name]

    def reset(self):
        self.epsilon = self.before  # generate the usual whole-game stream even with after=0
        pilot.EpsilonPolicy.reset(self)
        self.combat_explorations = 0
        self.escape_rng = np.random.Generator(np.random.PCG64(
            [ESCAPE_SEED, self.training_seed, self.env.episode_seed]))
        self.detector = Detector()
        self.events = []
        self.actions = []

    def q_values(self, obs):
        import torch
        with torch.no_grad():
            return self.greedy.model(torch.as_tensor(obs).unsqueeze(0))[0].numpy()

    def intervene(self, obs, mask, normal, explored, step):
        event = self.detector.observe(obs, mask)
        if event is None:
            return normal
        decision = choose(self.q_values(obs), mask, self.mode, self.escape_rng)
        action = decision["escape"]
        if action is not None:
            if not mask[action] or action == decision["greedy"]:
                raise RuntimeError("Invalid escape")
            self.detector.history.clear()
        else:
            action = normal
        self.events.append(dict(step=step, **event, gate_open=bool(obs[GATE_OPEN].any()),
                                mask="".join(str(int(m)) for m in mask), normal=normal,
                                explored=explored, **decision, executed=action,
                                changed=normal != action))
        return action

    def act(self, obs, state):
        previous = self.explorations
        normal = super().act(obs, state)
        if adaptive.in_combat(obs):
            return normal
        step = state["steps"] + 1
        action = self.intervene(obs, self.env.action_masks(), normal,
                                self.explorations > previous, step)
        self.actions.append(action)
        return action


class CheckedPolicy(LoopPolicy):
    """Only for small preflight checks. Shadow Adaptive B on the same observations."""

    def reset(self):
        super().reset()
        self.reference = adaptive.AdaptivePolicy(self.greedy, self.env, self.training_seed, "B")
        self.reference.reset()
        if not np.array_equal(self.draws, self.reference.draws):
            raise RuntimeError("RNG mismatch")
        self.checked = 0

    def act(self, obs, state):
        combat = adaptive.in_combat(obs)
        check = combat or (self.after == 0.10 and not self.events)
        action = super().act(obs, state)
        if combat and (self.events or self.detector.trace):
            raise RuntimeError("Combat intervention")
        if check:
            expected = self.reference.act(obs, state)
            actual = self.events[0]["normal"] if self.events else action
            if actual != expected or self.explorations != self.reference.explorations:
                raise RuntimeError("Adaptive B prefix mismatch")
            self.checked += 1
        return action


def play(path, cfg, seed, name, level, maps, test=False):
    env = adaptive.PhaseRecorder(level, cfg)
    policy = (CheckedPolicy if test else LoopPolicy)(pilot.load(path, cfg), env, seed, name)
    rows, events, traces = [], [], []
    try:
        for m in maps:
            games = []
            evaluate_seeds(env, policy, [m], games)
            game, = games
            if game.pop("seed") != m:
                raise RuntimeError("Wrong map")
            ids = dict(level=level, policy=name, training_seed=seed, map_seed=m)
            trace = policy.detector.trace
            steps = game["steps"]
            if len(trace) != steps - (env.cleared or steps):
                raise RuntimeError("Wrong number of post-combat decisions")
            traces.append(dict(**ids, states=" ".join(map(str, trace)),
                               actions="".join(map(str, policy.actions))))
            last = {sid: i for i, sid in enumerate(trace)}
            successful = []
            for event in policy.events:
                if event["escape"] is not None:
                    successful.append(event)
                index = event["step"] - env.cleared - 1
                event["returned"] = last[event["state_id"]] > index
                events.append(dict(**ids, **event))
            if test:
                game["checked_actions"] = policy.checked
            first = successful[0]["step"] if successful else None
            rows.append(dict(**ids, **game, explorations=policy.explorations,
                             combat_explorations=policy.combat_explorations,
                             post_explorations=policy.explorations - policy.combat_explorations,
                             all_dead=env.cleared is not None, survived_clear=env.survived,
                             last_death_step=env.cleared, gate_open_before=env.open_before,
                             gate_open_at_clear=env.open_at, gate_open=env.last_open,
                             post_steps=len(trace), detections=len(policy.events),
                             interventions=len(successful), unavailable=len(policy.events)-len(successful),
                             first_intervention=first, returned=any(e["returned"] for e in successful),
                             first_to_win=steps-first+1 if first and game["outcome"] == "win" else None))
    finally:
        env.close()
    return rows, events, traces


def require(value, msg):
    if not value:
        raise RuntimeError(msg)


def controlled():
    obs = np.zeros((22, 11, 11), dtype=np.float32)
    mask = np.array([False, True, False, True, True, False])
    q = np.array([100, 5, 99, 5, 2, 98])
    obs[ME, 0, 0] = 1
    d = Detector()
    obs[OPPONENTS, 1, 1] = 1
    for _ in range(25):
        require(d.observe(obs, mask) is None and not d.trace, "Combat guard")
    obs[OPPONENTS] = 0
    for period in (1, 2, 3, 4, 5):
        d = Detector()
        for t in range(25):
            obs[ME] = 0
            obs[ME, 0, t % period] = 1
            hit = d.observe(obs, mask)
            if period < 5 and t == 4 * period:
                require(hit and hit["stationary"] == (period == 1), "Cycle detection")
                break
            require(hit is None, "Premature detection or window overflow")
    d = Detector()
    for _ in range(4):
        d.observe(obs, mask)
    require(d.observe(obs, ~mask) is None, "Mask omitted")
    for channel in range(22):
        changed = obs.copy()
        changed[channel, 2, 2] = 1
        require(d.observe(changed, mask) is None, "Channel omitted")
    rng = np.random.default_rng(ESCAPE_SEED)
    require(choose(q, mask, "second", rng)["escape"] == 3, "Tie breaking")
    require({choose(q, mask, "random", rng)["escape"] for _ in range(64)} == {3, 4},
            "Random allowed alternatives")
    p = LoopPolicy(None, None, 0, "B")
    p.detector, p.events, p.escape_rng = Detector(), [], rng
    p.q_values = lambda _: q
    for i in range(1, 11):
        action = p.intervene(obs, mask, 1, False, i)
        require(action == (3 if i % 5 == 0 else 1) and len(p.detector.history) == i % 5,
                "Reset after escape")
    only = np.array([False, True, False, False, False, False])
    for i in range(11, 17):
        require(p.intervene(obs, only, 1, False, i) == 1, "Unavailable action")
    require(len(p.events) == 4 and p.events[-1]["escape"] is None and len(p.detector.history) == 6,
            "Unavailable escape cleared history")


def smoke(path, cfg):
    controlled()
    checks = []
    for level in adaptive.SOURCES:
        for name in POLICIES:
            args = (path, cfg, 0, name, level, pilot.MAPS[1:2] if level == "random" else pilot.MAPS[:1])
            result = play(*args, test=True)
            require(result == play(*args, test=True), "Non-reproducible smoke test")
            row = result[0][0]
            if level == "random":
                require(row["interventions"] > 0, "No intervention in random smoke test")
            checks.append({k: row[k] for k in ("level", "policy", "map_seed", "checked_actions",
                                               "last_death_step", "first_intervention", "outcome")})
    return checks


def prior_games(settings):
    saved = adaptive.saved_games(settings)
    prior = json.loads((ADAPTIVE / "config.json").read_text("utf-8"))
    for field in ("models", "env", "map_to_bot_seeds", "root_seed", "device", "torch_threads"):
        require(prior[field] == json.loads(json.dumps(settings[field])), field)
    for level in adaptive.SOURCES:
        for name in adaptive.POLICIES:
            path = ADAPTIVE / f"games_{level}_{name}.csv"
            with path.open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            require(len(rows) == len(adaptive.KEYS) and {adaptive.key(r) for r in rows} == adaptive.KEYS,
                    "Incomplete adaptive results")
            settings["input_sha256"][path.as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
            saved[level, name] = {adaptive.key(r): r for r in rows}
    return saved


def main():
    start = time.perf_counter()
    models, cfg = pilot.checkpoints()
    settings = dict(started=utc_now(), git=git_info(), versions=dependency_versions(),
                    command="python -m experiments.dqn.loop_pilot", models=models, env=asdict(cfg),
                    workers=pilot.WORKERS, device="cpu", torch_threads=1,
                    map_to_bot_seeds={m: [bot_seed(m, i) for i in NPC_IDS] for m in pilot.MAPS},
                    static_sources=adaptive.SOURCES, adaptive_source=ADAPTIVE, input_sha256={},
                    opponents=["3 x random", "3 x rule"], root_seed=pilot.ROOT_SEED,
                    escape_seed=ESCAPE_SEED, rng="PCG64([root seed, training seed, map seed]) per stream. "
                    "Normal draw per step as in pilot. Escape choice only on available random overrides.",
                    combat=0.01, post_epsilon_and_escape=POLICIES, window=WINDOW, threshold=THRESHOLD,
                    state="Exact 22-channel float32 observation and boolean mask. Per-game local IDs.",
                    stationary="Unchanged ME position from earliest matching state in window through now",
                    step="One-based action number. First-to-win includes the escape action.",
                    returned="Any later post-combat decision matches any successfully intervened state",
                    explorations="Epsilon branch draws before overrides, including greedy coincidences",
                    intervention="Available override, even if normal exploration chose that same action")
    prior_games(settings)
    settings["smoke_excluded"] = smoke(models[0]["path"], cfg)
    print("Smoke passed", settings["smoke_excluded"], flush=True)
    out = new_run_dir("dqn-loop", pilot.MAPS.start, "runs/diagnostics")
    print(out, flush=True)
    for path in (__file__, pilot.__file__, adaptive.__file__):
        shutil.copyfile(path, out / Path(path).name)
    write_json(out / "config.json", settings)
    began = time.perf_counter()
    games, events, traces = [], [], []
    with ProcessPoolExecutor(max_workers=pilot.WORKERS) as pool:
        tasks = [pool.submit(play, models[s]["path"], cfg, s, name, level, pilot.MAPS[i:i+10])
                 for i in range(0, len(pilot.MAPS), 10) for s in pilot.TRAINING
                 for name in POLICIES for level in adaptive.SOURCES]
        for task in as_completed(tasks):
            rows, escapes, states = task.result()
            games.extend(rows)
            events.extend(escapes)
            traces.extend(states)
            if len(games) % 100 == 0:
                print(f"{len(games)}/3000 in {time.perf_counter()-began:.1f}s", flush=True)
    elapsed = time.perf_counter() - began
    for filename, data in (("games.csv", games), ("interventions.csv", events),
                           ("post_combat.csv", traces)):
        pilot.save(out, filename, sorted(data, key=lambda r: (r["level"], r["policy"], adaptive.key(r))))
    meta = dict(finished=utc_now(), games=len(games), steps=sum(r["steps"] for r in games),
                pilot_seconds=elapsed, total_seconds=time.perf_counter()-start)
    write_json(out / "meta.json", meta)
    print(meta, flush=True)


if __name__ == "__main__":
    main()
