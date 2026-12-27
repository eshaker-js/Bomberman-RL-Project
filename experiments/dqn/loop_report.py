"""Offline checks and tables. Run python -m experiments.dqn.loop_report RUN_DIRECTORY."""

import csv
import hashlib
import json
import shutil
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.dqn import adaptive_epsilon as adaptive
from experiments.dqn import epsilon_pilot as pilot
from experiments.dqn import loop_pilot as loop
from experiments.dqn.loop_pilot import require
from rl.run_logging import write_json

REFERENCES = {"greedy": 0.0, "static_010": 0.01, "adaptive_B": "B"}
LABELS = {0.0: "Greedy", 0.01: "Static 0.01", 0.05: "Static 0.05", 0.1: "Static 0.10",
          **{p: f"Adaptive {p}" for p in adaptive.POLICIES},
          **{f"Loop {p}": f"Loop {p}" for p in loop.POLICIES}}


def read(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def gid(r):
    return r["level"], r["policy"], *adaptive.key(r)


def decode(row):
    return {k: (v == "True" if v in ("True", "False") else int(v) if v.isdigit()
                else None if not v else v) for k, v in row.items()}


def suffix(trace):
    """Descriptive only. Longest exact periodic suffix with at least three full copies."""
    length, period = 0, None
    for p in range(1, len(trace) // 3 + 1):
        if trace[-1] != trace[-1-p] or trace[-p:] != trace[-2*p:-p]:
            continue
        n = 2*p
        while n < len(trace) and trace[-n-1] == trace[-n-1+p]:
            n += 1
        if n >= 3*p and n > length:
            length, period = n, p
            if length == len(trace):
                break
    return length, period


def validate(row, trace, events, coins, ref):
    level, name, s, m = gid(row)
    states = list(map(int, trace["states"].split()))
    steps = row["steps"]
    split = row["last_death_step"] or steps
    require(0 < split <= steps <= 800 and steps-split == len(states) == row["post_steps"]
            and len(states) == len(trace["actions"]), "Trace length")
    require(row["outcome"] != "timeout" or steps == 800, "Early timeout")
    for k in ("last_death_step", "gate_open_at_clear", "survived_clear", "combat_explorations"):
        require(row[k] == ref[k], f"Adaptive B combat mismatch {k}")
    if not states or (name == "C" and not events):
        for k in ("steps", "outcome", "self_kill", "kills", "crates", "explorations", "gate_open"):
            require(row[k] == ref[k], f"Unchanged policy mismatch {k}")
    post, mode = loop.POLICIES[name]
    require(int((coins[:split] < 0.01).sum()) == row["combat_explorations"]
            and int((coins[split:steps] < post).sum()) == row["post_explorations"]
            and row["combat_explorations"]+row["post_explorations"] == row["explorations"],
            "Exploration draws")
    # Independently replay the trigger condition from recorded exact state IDs.
    start, count, available = 0, 0, 0
    returned = False
    for i, sid in enumerate(states):
        window = states[max(start, i-19):i+1]
        if window.count(sid) < 5:
            continue
        e = events[count]
        count += 1
        require(e["step"] == split+i+1 and e["state_id"] == sid
                and e["occurrences"] == window.count(sid)
                and e["span"] == len(window)-1-window.index(sid), "Detector mismatch")
        require(e["executed"] == int(trace["actions"][i]) and e["mask"][e["executed"]] == "1"
                and e["mask"][e["greedy"]] == "1" and e["mask"][e["normal"]] == "1"
                and e["explored"] == (coins[split+i] < post), "Action/mask mismatch")
        if e["escape"] is None:
            require(e["mask"].count("1") == 1 and e["normal"] == e["executed"], "Unavailable")
            continue
        available += 1
        require(e["greedy"] != e["escape"] == e["executed"] and e["mask"][e["second"]] == "1"
                and (mode == "random" or e["escape"] == e["second"])
                and float(e["escape_gap"]) >= float(e["second_gap"]) >= 0, "Ranking")
        require(e["returned"] == (sid in states[i+1:]), "Revisit mismatch")
        returned |= e["returned"]
        start = i+1
    require(len(events) == count == row["detections"] and available == row["interventions"]
            and row["returned"] == returned and count-available == row["unavailable"], "Event totals")
    row["suffix_length"], row["suffix_period"] = suffix(states) if row["outcome"] == "timeout" else (None, None)
    row["distinct_post_states"] = len(set(states))


def mean(values):
    values = list(values)
    return statistics.mean(values) if values else None


def metrics(rows, events):
    values = adaptive.metrics(rows)
    detections = [e for r in rows for e in events[gid(r)]]
    success = [e for e in detections if e["escape"] is not None]
    affected = [r for r in rows if r["interventions"]]
    failed = [r for r in rows if r["outcome"] != "win"]
    timeouts = [r for r in failed if r["outcome"] == "timeout"]
    ab_timeouts = [r for r in rows if r["adaptive_B"] == "timeout"]
    return dict(**values, detected_games=sum(r["detections"] > 0 for r in rows),
                detected_rate=mean(r["detections"] > 0 for r in rows),
                detections=len(detections), stationary_rate=mean(e["stationary"] for e in detections),
                movement_rate=mean(not e["stationary"] for e in detections),
                affected=len(affected), interventions=len(success), unavailable=len(detections)-len(success),
                interventions_per_game=len(success)/len(rows),
                interventions_per_affected=mean(r["interventions"] for r in affected),
                open_rate=mean(e["gate_open"] for e in success),
                changed_actions=sum(e["changed"] for e in success),
                overridden_draws=sum(e["explored"] for e in success),
                second_gap=mean(float(e["second_gap"]) for e in success),
                escape_gap=mean(float(e["escape_gap"]) for e in success),
                returned_games=sum(r["returned"] for r in affected),
                returned_rate=mean(r["returned"] for r in affected),
                returned_all_rate=mean(r["returned"] for r in rows),
                first_to_win=mean(r["first_to_win"] for r in affected if r["outcome"] == "win"),
                timeout_despite=sum(r["interventions"] > 0 for r in timeouts),
                timeout_returned=sum(r["returned"] for r in timeouts),
                timeout_detected_rate=mean(r["detections"] > 0 for r in timeouts),
                failed_detected_rate=mean(r["detections"] > 0 for r in failed),
                adaptive_B_timeouts=len(ab_timeouts),
                adaptive_B_timeouts_detected=sum(r["detections"] > 0 for r in ab_timeouts),
                adaptive_B_timeouts_won=sum(r["outcome"] == "win" for r in ab_timeouts))


def paired(rows, reference):
    gained = sum(r[reference] != "win" and r["outcome"] == "win" for r in rows)
    lost = sum(r[reference] == "win" and r["outcome"] != "win" for r in rows)
    return dict(gained=gained, lost=lost, net=gained-lost, delta_pp=100*(gained-lost)/len(rows))


def combine(out, arms):
    tables = []
    for s in [None, *pilot.TRAINING]:
        keys = [k for k in adaptive.KEYS if s is None or k[0] == s]
        for policy, label in LABELS.items():
            counts = [sum(arms[level, policy][k]["outcome"] == "win" for k in keys)
                      for level in ("random", "rule")]
            if policy == 0:
                base = counts
            tables.append(dict(training_seed=s, policy=label, random_win_pct=100*counts[0]/len(keys),
                               rule_win_pct=100*counts[1]/len(keys),
                               random_delta_pp=100*(counts[0]-base[0])/len(keys),
                               rule_delta_pp=100*(counts[1]-base[1])/len(keys),
                               equal_weight_win_pct=50*sum(counts)/len(keys)))
    pilot.save(out, "combined.csv", tables[:len(LABELS)])
    pilot.save(out, "combined_per_seed.csv", tables[len(LABELS):])


def main(out):
    start = time.perf_counter()
    cfg = json.loads((out/"config.json").read_text())
    hashes = cfg["input_sha256"].copy()
    saved = loop.prior_games(cfg)
    require(cfg["input_sha256"] == hashes, "Prior files changed")
    for model in cfg["models"].values():
        require(hashlib.sha256(Path(model["path"]).read_bytes()).hexdigest() == model["sha256"],
                "Checkpoint changed")
    traces = {gid(r): r for r in read(out/"post_combat.csv")}
    events = defaultdict(list)
    for item in read(out/"interventions.csv"):
        e = decode(item)
        e["mask"] = item["mask"]
        events[gid(e)].append(e)
    draws = {(s, m): np.random.Generator(np.random.PCG64([cfg["root_seed"], s, m]))
             .random((800, 7))[:, 0] for s, m in adaptive.KEYS}
    rows = [decode(r) for r in read(out/"games.csv")]
    require(len(rows) == len(traces) == 3000 and set(events) <= traces.keys(), "Invalid game keys")
    for r in rows:
        level, name, s, m = gid(r)
        for label, ref in REFERENCES.items():
            prior = saved[level, ref][s, m]
            r[label] = prior["outcome"]
            r[label+"_steps"] = int(prior["steps"])
        r["baseline"], r["matched_outcome"] = r["greedy"], r["static_010"]
        validate(r, traces[gid(r)], events[gid(r)], draws[s, m], decode(saved[level, "B"][s, m]))
    pooled, seeds, stats, pairs, seed_pairs = [], [], [], [], []
    for level in adaptive.SOURCES:
        for name in loop.POLICIES:
            group = [r for r in rows if (r["level"], r["policy"]) == (level, name)]
            require(len(group) == 500 and {adaptive.key(r) for r in group} == adaptive.KEYS, "Pairs")
            saved[level, f"Loop {name}"] = {adaptive.key(r): r for r in group}
            pilot.save(out, f"games_{level}_{name}.csv", group)
            ids = dict(level=level, policy=name)
            results = metrics(group, events)
            pooled.append(dict(**ids, **results))
            by_seed = [[r for r in group if r["training_seed"] == s] for s in pilot.TRAINING]
            local = [dict(**ids, training_seed=s, **metrics(batch, events))
                     for s, batch in enumerate(by_seed)]
            seeds.extend(local)
            for field in results:
                vals = [r[field] for r in local if r[field] is not None]
                stats.append(dict(**ids, metric=field, seeds=len(vals), mean=mean(vals),
                                  sd=statistics.stdev(vals) if len(vals)>1 else None))
            for ref in REFERENCES:
                per = [dict(**ids, reference=ref, training_seed=s, **paired(batch, ref))
                       for s, batch in enumerate(by_seed)]
                seed_pairs.extend(per)
                net = [r["net"] for r in per]
                pairs.append(dict(**ids, reference=ref, **paired(group, ref),
                                  improved=sum(n>0 for n in net), tied=net.count(0),
                                  regressed=sum(n<0 for n in net), mean_net=mean(net),
                                  sd_net=statistics.stdev(net)))
    for filename, data in (("summary", pooled), ("per_seed", seeds), ("seed_stats", stats),
                           ("paired", pairs), ("paired_per_seed", seed_pairs)):
        pilot.save(out, filename+".csv", data)
    combine(out, saved)
    shutil.copyfile(__file__, out / Path(__file__).name)
    write_json(out/"verification.json", dict(
        command=f"python -m experiments.dqn.loop_report {out.as_posix()}",
        checked_games=len(rows), checked_detections=sum(map(len, events.values())),
        checks="Input hashes, weights, pairings, combat boundaries, exploration draws, "
        "trigger steps, resets, masks, Q gap order, revisits and unchanged C outcomes without triggers",
        rates="Pooled fractions. Sample SD over models, undefined quantities blank. "
        "Returned rate among affected games and returned_all_rate among all. "
        "First-to-win averaged over wins with an intervention. Includes the override step.",
        suffix="Longest exact terminal periodic run with >=3 full copies of decision-state IDs. "
        "Descriptive only, ties favor shorter periods. No policy reads this statistic.",
        report_seconds=time.perf_counter()-start))
    print("Verified", len(rows), "games and", sum(map(len, events.values())), "detections")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
