"""Quick DQN speed benchmark: real training steps, five fixed settings.

Run from the repository root:

    python -m rl.benchmark_dqn                       # about 5 to 10 minutes
    python -m rl.benchmark_dqn --opponents rule      # one opponent level only

Each setting builds a ``rl.train_dqn.DQNTrainer`` with the DQN algorithm of
``experiments/dqn/d13_filter.json`` (the same for every setting) and a
smaller replay (50,000) with a short warm-up (5,000 random transitions),
then trains for a few untimed updates (CUDA kernels, allocator) and times
about 20,000 transitions with real gradient updates. Only the runtime
differs between settings:

    device  n_envs  vec_env  torch_threads
    cuda    8       dummy    1
    cuda    8       subproc  1
    cuda    12      subproc  1
    cuda    4       dummy    1
    cpu     8       dummy    4

Epsilon is at its final value from the end of the warm-up on (benchmark
only), so every timed step pays the greedy forward pass, as most of a real
run does. The env is d13's (danger map, cautious filter) against
``--opponents`` (default: noisy10 and rule, the levels most of the PPO chain
plays; idle and noisy25 are faster).

Reported per setting and opponent level: transitions/s and updates/s
(timed part only), the time split (acting, env stepping, learning and
replay), memory, the replay's size at d13's 500,000 capacity, and the
estimated hours for 7M (d13), 29M (one seed of the chain) and 290M (10
seeds) transitions, without and with d13's evaluation during training (50
games every 500k, timed on a probe). A setting needing CUDA is skipped
(recorded) without a usable GPU.

Memory (Windows), two different quantities, for this process and summed
over the subproc workers:

- physical: the working set, the RAM pages a process has resident now. A
  worker's working set includes the DLL pages (torch, CUDA) it shares with
  the other processes, so the sum over workers is an upper bound.
- committed: private bytes, the memory a process has reserved against the
  system's commit limit (RAM + page file), resident or not. Windows refuses
  allocations once the total commit reaches the limit, whatever the free
  RAM, and importing torch commits about 1.4 GB per process.

Both are measured with the benchmark's 50,000 replay and projected to the
full 500,000 replay (adding the missing replay bytes: numpy commits the
whole replay when it is created, and its rows become resident as they
fill). ``system_before`` records the commit limit, the available commit and
the available RAM just before each setting starts, and the commit a fresh
training run could use (the available commit plus what this benchmark
process holds itself); the projected commit has to fit in that.

Writes ``runs/<time>_benchmark-dqn_seed0/benchmark.json`` and prints a table.
"""

import argparse
import ctypes
import dataclasses
import sys
import time
from pathlib import Path

import torch

from rl.benchmark_ppo import machine_info
from rl.dqn import ReplayBuffer
from rl.run_logging import ROOT, dependency_versions, git_info, new_run_dir, utc_now, write_json
from rl.train_dqn import DQNTrainer, load_json_config

SETTINGS = (
    {"device": "cuda", "n_envs": 8, "vec_env": "dummy", "torch_threads": 1},
    {"device": "cuda", "n_envs": 8, "vec_env": "subproc", "torch_threads": 1},
    {"device": "cuda", "n_envs": 12, "vec_env": "subproc", "torch_threads": 1},
    {"device": "cuda", "n_envs": 4, "vec_env": "dummy", "torch_threads": 1},
    {"device": "cpu", "n_envs": 8, "vec_env": "dummy", "torch_threads": 4},
)
BASE_CONFIG = ROOT / "experiments" / "dqn" / "d13_filter.json"
FULL = {"buffer_size": 50_000, "learning_starts": 5_000, "settle": 2_000, "timed": 20_000,
        "probe_games": 4}
QUICK = {"buffer_size": 1_000, "learning_starts": 256, "settle": 48, "timed": 192,
         "probe_games": 1}
TARGETS = {"d13_7M": 7_000_000, "chain_29M": 29_000_000, "chain_10_seeds_290M": 290_000_000}
EVAL_EVERY, EVAL_GAMES = 500_000, 50
D13_REPLAY = 500_000


class _Counters(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]


def process_memory_mb(pid: int | None = None) -> dict | None:
    """``{"working_set_mb", "peak_working_set_mb", "private_mb"}`` of a process (Windows only)."""
    if sys.platform != "win32":
        return None
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.restype = ctypes.c_void_p
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    query = 0x1000 | 0x0010  # PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ
    handle = kernel32.GetCurrentProcess() if pid is None else kernel32.OpenProcess(query, False,
                                                                                  pid)
    if not handle:
        return None
    try:
        counters = _Counters()
        counters.cb = ctypes.sizeof(_Counters)
        ok = kernel32.K32GetProcessMemoryInfo(ctypes.c_void_p(handle), ctypes.byref(counters),
                                              counters.cb)
        if not ok:
            return None
        mb = 1024 * 1024
        return {"working_set_mb": round(counters.WorkingSetSize / mb, 1),
                "peak_working_set_mb": round(counters.PeakWorkingSetSize / mb, 1),
                "private_mb": round(counters.PagefileUsage / mb, 1)}
    finally:
        if pid is not None:
            kernel32.CloseHandle(ctypes.c_void_p(handle))


class _MemoryStatus(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def system_memory_mb() -> dict | None:
    """RAM and commit of the whole system now (Windows only).

    ``commit_limit_mb`` is RAM + page file (``ullTotalPageFile``),
    ``commit_available_mb`` what can still be committed.
    """
    if sys.platform != "win32":
        return None
    status = _MemoryStatus()
    status.dwLength = ctypes.sizeof(_MemoryStatus)
    if not ctypes.WinDLL("kernel32").GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    mb = 1024 * 1024
    return {"ram_total_mb": round(status.ullTotalPhys / mb), "ram_available_mb":
            round(status.ullAvailPhys / mb), "commit_limit_mb": round(status.ullTotalPageFile / mb),
            "commit_available_mb": round(status.ullAvailPageFile / mb)}


def worker_pids(trainer: DQNTrainer) -> list:
    return [p.pid for p in getattr(trainer.vec, "processes", [])]


def hours(transitions: int, per_second: float) -> float:
    return round(transitions / per_second / 3600, 2) if per_second else float("nan")


def measure(base, setting: dict, opponents: str, sizes: dict) -> dict:
    """Train one setting for ``sizes["timed"]`` timed transitions; its measurements."""
    cfg = dataclasses.replace(
        base, **setting, opponents=opponents, stages=(), eval_opponents=None,
        buffer_size=sizes["buffer_size"], learning_starts=sizes["learning_starts"],
        exploration_transitions=sizes["learning_starts"], eval_every=0, checkpoint_every=0,
        total_timesteps=10 ** 9 - (10 ** 9 % setting["n_envs"]), high_priority=False)
    torch.set_num_threads(setting["torch_threads"])
    cuda = cfg.device == "cuda"
    row = {**setting, "opponents": opponents, "system_before": system_memory_mb()}
    own = process_memory_mb()
    if row["system_before"] and own:
        # A fresh training run would also get the commit this benchmark process holds.
        row["system_before"]["commit_available_for_a_fresh_run_mb"] = round(
            row["system_before"]["commit_available_mb"] + own["private_mb"])
    trainer = DQNTrainer(cfg, 0)
    try:
        trainer.open_envs()
        trainer.run_steps(cfg.learning_starts + sizes["settle"])
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        trainer.timing = dict.fromkeys(trainer.timing, 0.0)
        steps0, updates0 = trainer.num_timesteps, trainer.gradient_updates
        began = time.perf_counter()
        trainer.run_steps(sizes["timed"])
        if cuda:
            torch.cuda.synchronize()
        seconds = time.perf_counter() - began
        transitions = trainer.num_timesteps - steps0
        updates = trainer.gradient_updates - updates0
        main_memory = process_memory_mb()
        workers = [process_memory_mb(pid) for pid in worker_pids(trainer)]
        replay_row = ReplayBuffer.bytes_per_transition(trainer.obs_shape)
        row.update({
            "timed_transitions": transitions, "timed_updates": updates,
            "seconds": round(seconds, 2),
            "transitions_per_second": round(transitions / seconds, 1),
            "updates_per_second": round(updates / seconds, 1),
            "share": {k: round(v / seconds, 3) for k, v in trainer.timing.items()},
            "main_process": main_memory,
            "workers": len(workers),
            "workers_working_set_mb": round(sum(w["working_set_mb"] for w in workers if w), 1)
            if workers else 0.0,
            "workers_private_mb": round(sum(w["private_mb"] for w in workers if w), 1)
            if workers else 0.0,
            "replay_mb_at_500k": round(replay_row * D13_REPLAY / 2 ** 20, 1),
            "replay_mb_measured": round(trainer.replay.nbytes / 2 ** 20, 1),
            "gpu_peak_reserved_mb": round(torch.cuda.max_memory_reserved() / 2 ** 20, 1)
            if cuda else None,
        })
        if main_memory:
            # Rows filled so far are resident already; the whole allocation is committed.
            unfilled = replay_row * (D13_REPLAY - trainer.replay.size) / 2 ** 20
            missing = replay_row * D13_REPLAY / 2 ** 20 - row["replay_mb_measured"]
            row["projected_at_500k_replay"] = {
                "physical_mb": round(main_memory["working_set_mb"] + unfilled
                                     + row["workers_working_set_mb"]),
                "committed_mb": round(main_memory["private_mb"] + missing
                                      + row["workers_private_mb"]),
            }
            if row["system_before"] and own:
                row["projected_at_500k_replay"]["fits_available_commit"] = (
                    row["projected_at_500k_replay"]["committed_mb"]
                    < row["system_before"]["commit_available_for_a_fresh_run_mb"])
        row["eval_seconds_per_game"] = eval_probe(trainer, sizes["probe_games"])
        tps = row["transitions_per_second"]
        eval_hours = {name: round((n // EVAL_EVERY + 1) * EVAL_GAMES
                                  * row["eval_seconds_per_game"] / 3600, 2)
                      for name, n in TARGETS.items()}
        row["hours_training_only"] = {name: hours(n, tps) for name, n in TARGETS.items()}
        row["hours_with_eval"] = {name: round(row["hours_training_only"][name] + eval_hours[name],
                                              2) for name in TARGETS}
    finally:
        trainer.close()
    return row


def eval_probe(trainer: DQNTrainer, games: int) -> float:
    """Seconds per game of the greedy evaluation during training (the trainer's own path)."""
    from rl.bomberman_env import BombermanGymEnv
    from rl.dqn import DQNPolicy
    from rl.evaluate_agent import evaluate_seeds
    from rl.seeds import train_eval_seeds
    cfg = trainer.cfg
    env = BombermanGymEnv(cfg.opponents, cfg.env)
    try:
        policy = DQNPolicy(trainer.online, cfg.env.action_mask, cfg.env.trap_bomb)
        began = time.perf_counter()
        evaluate_seeds(env, policy, train_eval_seeds(games))
        return round((time.perf_counter() - began) / games, 3)
    finally:
        env.close()


def print_table(rows: list) -> None:
    print(f"{'device':>6} {'envs':>4} {'vec':>7} {'thr':>3} {'opponents':>9} "
          f"{'trans/s':>8} {'upd/s':>6} {'env%':>5} {'learn%':>6} {'phys GB':>7} "
          f"{'commit GB':>9} {'avail GB':>8} {'GPU MB':>7} {'7M h':>6} {'29M h':>6} "
          f"{'290M h':>7}")
    for r in rows:
        if "skipped" in r:
            print(f"{r['device']:>6} {r['n_envs']:>4} {r['vec_env']:>7} {r['torch_threads']:>3} "
                  f"{r['opponents']:>9}  skipped: {r['skipped']}")
            continue
        nan = float("nan")
        projected = r.get("projected_at_500k_replay", {})
        available = (r.get("system_before") or {}).get("commit_available_for_a_fresh_run_mb",
                                                       nan)
        h = r["hours_with_eval"]
        print(f"{r['device']:>6} {r['n_envs']:>4} {r['vec_env']:>7} {r['torch_threads']:>3} "
              f"{r['opponents']:>9} {r['transitions_per_second']:8.0f} "
              f"{r['updates_per_second']:6.0f} {100 * r['share']['env']:5.0f} "
              f"{100 * r['share']['learn']:6.0f} "
              f"{projected.get('physical_mb', nan) / 1024:7.1f} "
              f"{projected.get('committed_mb', nan) / 1024:9.1f} {available / 1024:8.1f} "
              f"{r['gpu_peak_reserved_mb'] or 0:7.0f} {h['d13_7M']:6.2f} "
              f"{h['chain_29M']:6.2f} {h['chain_10_seeds_290M']:7.1f}")
    print("phys GB / commit GB: projected physical RAM (working sets; an upper bound with "
          "subproc workers) and committed memory (private bytes) of this process plus all "
          "workers with the full 500k replay. avail GB: the commit a fresh training run could "
          "use (available before the setting, plus what this process held); the commit must "
          "fit in it. Hours include the evaluation "
          "during training (50 games every 500k).")


def main(argv: list | None = None) -> tuple[Path, dict]:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--opponents", nargs="+", default=["noisy10", "rule"],
                        help="opponent levels to time each setting against")
    parser.add_argument("--only", nargs="+", type=int, default=None,
                        help="setting numbers to run (1-5, in the order above)")
    parser.add_argument("--quick", action="store_true", help="tiny sizes (tests only)")
    parser.add_argument("--runs-dir", default=None, help="parent folder (default runs/)")
    args = parser.parse_args(argv)
    sizes = QUICK if args.quick else FULL
    base = load_json_config(BASE_CONFIG)
    chosen = [(i, s) for i, s in enumerate(SETTINGS, 1) if args.only is None or i in args.only]
    out = new_run_dir("benchmark-dqn", 0, args.runs_dir)
    results = {"started_at": utc_now(), "machine": machine_info(), "git": git_info(),
               "versions": dependency_versions(), "base_config": str(BASE_CONFIG),
               "sizes": sizes, "eval": {"every": EVAL_EVERY, "games": EVAL_GAMES},
               "command": [sys.executable, "-m", "rl.benchmark_dqn", *(argv or sys.argv[1:])],
               "rows": []}
    cuda = torch.cuda.is_available()
    threads = torch.get_num_threads()
    try:
        for opponents in args.opponents:
            for number, setting in chosen:
                if setting["device"] == "cuda" and not cuda:
                    row = {**setting, "opponents": opponents, "skipped": "CUDA not available"}
                else:
                    print(f"[{utc_now()}] setting {number}: {setting} vs {opponents}",
                          flush=True)
                    row = {"setting": number, **measure(base, setting, opponents, sizes)}
                results["rows"].append(row)
                write_json(out / "benchmark.json", results)
    finally:
        torch.set_num_threads(threads)
    results["finished_at"] = utc_now()
    write_json(out / "benchmark.json", results)
    print_table(results["rows"])
    print(f"results: {out / 'benchmark.json'}")
    return out, results


if __name__ == "__main__":
    main()
