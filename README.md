# Bomberman RL

**Basel Swaid, Jan Salama, Joelle Meheshem**  
Final project in Introduction to Reinforcement Learning, University of Haifa, December 2026

A Bomberman-style game built for our Reinforcement Learning course project, plus the tools to train an RL agent on it. The game is turn-based underneath: every character makes one move per tick. The rules engine (`game/environment.py`) runs without any window, so an agent can play thousands of games fast, while the retro game window (`ui/`) lets humans play the same rules in real time.

## Start here

1. **Read the [final report](docs/report/Learning_to_Win_at_Bomberman_Final_Report.pdf)** (PDF, 20 pages plus references).
2. **[Watch our agent play](#watch-our-agent-play)** against three rule bots. It takes a few commands.
3. **See [every experiment](docs/EXPERIMENTS.md)**, including the ones that failed.
4. **[Reproduce the results](docs/REPRODUCE.md)**: retrain the final agents, or only [download and evaluate them](docs/MODELS.md).

### Watch our agent play

You need Python 3.10 or newer and git. In Windows PowerShell:

```text
git clone https://github.com/eshaker-js/Bomberman-RL-Project
cd Bomberman-RL-Project
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
curl.exe -LO https://github.com/eshaker-js/Bomberman-RL-Project/releases/download/ppo-final-v1/ppo_final_filter_10seeds.zip
Expand-Archive ppo_final_filter_10seeds.zip -DestinationPath runs
.venv\Scripts\python -m ui --agent runs/ppo_final/filter/seed0 --eval-game 0
```

On Linux or macOS use `.venv/bin/python`, `curl` and `unzip ppo_final_filter_10seeds.zip -d runs` instead. The download is about 230 MB.

In the window choose **Agent Spectator**, then **RULE** (3 rule bots), with the arrow keys and Enter. The agent is the blue character. Keys 1, 2 and 4 set the speed. More about this mode is under [Agent Spectator](#agent-spectator).

## What is in each folder

- `game/environment.py`: the rules engine (board, movement, bombs, flames, gate, outcome, `reset`, `step`)
- `game/play.py`: the original simple debug client (old timing, single player)
- `ui/`: the retro game window (`python -m ui`)
- `agents/`: baseline bots, match runner and evaluation
- `rl/`: everything about learning
  - `bomberman_env.py`, `observation.py`, `config.py`: the Gymnasium environment, what the agent sees, and every training value
  - `danger.py`, `safety.py`: the danger map, the safety filter and the trap
  - `train_tabular.py`, `train_ppo.py`, `train_dqn.py`: the three algorithms (`dqn.py` and `dqn_envs.py` belong to DQN)
  - `run_ppo_seeds.py`, `curriculum.py`, `init_model.py`: plans over several seeds, training stages, and continuing from a saved model
  - `eval_protocol.py`, `evaluate_agent.py`, `seeds.py`: the evaluation, and the game seeds that training never plays
  - `benchmark_*.py`, `plot_*.py`, `sweep_tabular.py`, `diagnose_dqn.py`: speed tests, figures, the tabular sweep and a DQN diagnosis
- `experiments/`: the plan files of the runs (`tabular/`, `ppo/`, `dqn/`). `ppo/final/` is the final recipe, `ppo/t19_ablation/` repeats phase 2 with one change removed, and `ppo_reference/` holds copies of four of its plans for the DQN tests. `checks/` has the scripts of [docs/CHECKS.md](docs/CHECKS.md)
- `tests/`: all tests
- `docs/`: the documents listed under [Results](#results), the figures and their data
- `docs/WORKFLOW.md`: our checklist for every work session

## Results

Our final agent, PPO with a danger map and a safety filter, wins **91.65%** of its games against three rule bots. Our target was 70%. Each trained agent below ran on 10 seeds, and every model played the same 200 games per opponent level. Win %, mean over the seeds:

| Agent | 3 random | 3 noisy50 | 3 noisy25 | 3 noisy10 | **3 rule bots** |
| --- | --- | --- | --- | --- | --- |
| **PPO** (final agent) | 86.0 | 87.9 | 92.2 | 95.5 | **91.65** (95% CI 89.4 to 93.9) |
| DQN, same rewards, curriculum, filter and step budget | 36.35 | 42.4 | 54.5 | 80.0 | **77.5** (95% CI 71.8 to 83.2) |
| Our rule bot, playing as the agent (no learning) | 100 | 99 | 97.5 | 96 | **0.5** |

A noisy bot is a rule bot that makes a random move 50%, 25% or 10% of the time.

![Win rate of the ten final PPO models on every opponent level, next to the rule bot](docs/figures/ppo_ladder.png)

- **The agent needs its safety filter.** With the filter switched off, the same ten PPO models win none of 10,000 games. PPO trained without the filter, with the same number of steps, wins 1 of 2,000 games against rule bots.
- **It is weaker against random bots than against rule bots.** All its non-wins against random bots are timeouts, and more than half of those come from one seed (seed 7, 24.5% wins). DQN has the same problem, more strongly.

Where to find what:

| Document | What it holds |
| --- | --- |
| [Final report (PDF)](docs/report/Learning_to_Win_at_Bomberman_Final_Report.pdf) | the whole project: problem, methods, results, discussion. The LaTeX source is in [docs/report/latex](docs/report/latex/) |
| [docs/REPRODUCE.md](docs/REPRODUCE.md) | how to train and evaluate the final PPO agents from scratch, and the numbers to expect |
| [docs/MODELS.md](docs/MODELS.md) | download the trained PPO and DQN models (releases `ppo-final-v1` and `dqn-final-v1`), watch them and evaluate them |
| [docs/DQN.md](docs/DQN.md) | the DQN agent and its comparison with PPO |
| [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) | one row per experiment, including the ones that failed |
| [docs/CHECKS.md](docs/CHECKS.md) | the extra checks behind the report: new maps, random moves, what the networks know about danger, training-log numbers, phase 2 with one change removed |
| [docs/history.md](docs/history.md) | our work log. "Task N" in the code and the docs refers to it |

## Install

From this directory, with Python 3.10 or newer:

```text
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On Linux or macOS the second line is `source .venv/bin/activate`. `requirements.txt` gives minimum versions. To get the exact versions of our final runs (Python 3.13), install `requirements-lock.txt` instead.

## Play

From the repository root:

```text
python -m ui
```

The start screen offers three modes:

- **Free World:** you alone on a random map, to try the rules
- **Player vs Bots:** you against 3 bots (Random, Rule or Mixed)
- **Agent Spectator:** watch a trained PPO or DQN agent play against 3 bots, or two agents side by side (see below)

### Controls

| Key | Action |
| --- | --- |
| Arrow keys or WASD | Move (hold to keep walking) |
| Space | Place a bomb |
| Arrows + Enter | Choose in menus |
| Esc | Pause (resume, restart, menu); quit on the start screen |

The game ticks by itself every 250 ms. The last key you pressed during a tick is your move; no key means you wait. Each game starts with a short READY… GO!

### Agent Spectator

Start the window with the run folder of a trained agent (the same folder `python -m rl.evaluate_agent --run` takes, the one with `config.json` and `model.zip` for PPO or `model.pt` for DQN). [docs/MODELS.md](docs/MODELS.md) has our trained PPO and DQN agents to download:

```text
python -m ui --agent runs/ppo_final/filter/seed0
python -m ui --agent <run folder> --seed 0
python -m ui --agent <run folder> --eval-game 0
python -m ui --agent <PPO run folder> --agent2 <DQN run folder> --scale 2
```

- `--agent2` loads a second agent, and both play the same game side by side.
- `--eval-game K` starts at game K (0 to 199) of the evaluation, the same as `--seed` 1,000,000 + K.
- `--scale N` (1 to 6) sets the window size. Use a smaller number if the window doesn't fit your screen.

Then choose **Agent Spectator** and the opponents: 3 rule bots, 3 noisy10 bots, 3 random bots, or the training table (1 rule bot and 2 noisy10 bots in random seats). The agent (blue, character 0) plays by itself, game after game.

- It plays exactly as it trained (danger map, safety filter, trap, read from the run's `config.json`) and always takes its most likely move, like the evaluation. A game on seed `s` is move for move the game `rl.evaluate_agent` plays on seed `s`, so `--seed N` opens on a game you know from an eval and then goes on with N+1, N+2, ... Without `--seed` every game gets a random seed.
- A game that reaches 800 ticks ends as a timeout, as in the evaluation.
- The line over the top wall counts the wins, losses, draws and timeouts watched since choosing the opponents. A restarted game is not counted twice.
- Loading the agent needs torch, stable-baselines3 and sb3-contrib. Without `--agent` the spectator page says no agent is loaded.

| Key | Action |
| --- | --- |
| 1, 2, 4 | Speed: 1x, 2x or 4x (250, 125 or 62 ms per tick) |
| N | Next game |
| D | Show or hide the agent's danger map and safety filter |
| Esc | Pause (resume, restart this game, next game, menu) |

With D on, the board shows what the agent sees and may do before its next move, computed with the same code as its observation and its filter: every cell a known blast will reach is tinted (red: burns on the next move, orange: later, stronger the sooner), every move the safety filter forbids gets a white X, and the line over the bottom wall gives the agent's last move and whether a bomb is allowed now (BOMB OK, BOMB BLOCKED, or TRAP: BOMB FORCED when the trap forces it). For an agent trained without the filter it says NO FILTER and whether a bomb would leave a way out.

## The game

- **Map:** 11×11 with fixed walls and pillars. Crates are either the fixed layout or placed randomly (18 crates) from a seed, always keeping the four corners clear.
- **Characters:** the player (or agent) starts at `(1, 1)`; up to three NPCs start in the other corners. Characters can pass through each other and share a cell.
- **Bombs:** one active bomb per character (more with the extra bomb buff). A bomb explodes after 4 ticks (1 s) with a blast of 2 cells in each direction (more with the range buff). Walls stop the blast, crates are destroyed and stop it, and a blast that reaches another bomb sets it off in the same tick (chain reaction). A new bomb blocks movement from the next tick; you can step off your own bomb but not back on.
- **Flames:** a blast keeps burning for 4 ticks (about 1 s). Anyone standing on or walking into a burning cell dies, including the bomb's owner.
- **Gate:** hidden under the center crate at `(5, 5)`. It is revealed when that crate is destroyed and opens once every NPC is dead.
- **Outcome:** **win** by standing on the open gate, **draw** if you die together with the last NPC, **loss** on any other death. Any outcome ends the game.

The real game's timing is defined once as `GAME_RULES` in `game/environment.py` (fuse 4, flames 4, buffs on). `BombermanEnv()` on its own still uses the original values (fuse 4, flames 1, no buffs), which the older tests rely on; the real game is `BombermanEnv(**GAME_RULES)`.

## Using the engine from code

```python
from game.environment import BombermanEnv, GAME_RULES, Action

env = BombermanEnv(with_npcs=True, random_crates=True, **GAME_RULES)
state = env.reset(seed=42)
state = env.step(Action.RIGHT, {1: Action.BOMB})  # NPCs left out wait
print(state["outcome"], state["events"])
```

`get_state()` returns the board, characters, bombs, burning flames, the gate, the outcome, the rules in use, and the events of the last tick (deaths, destroyed crates, chain reactions, gate changes).

## Bots

`agents/` has two baseline bots: a **random bot** and a **rule bot** that escapes blasts, breaks crates and goes after opponents. Compare them with:

```text
python -m agents.evaluate
```

(Without `--game-rules` the evaluation scripts use the original timing.)

## Buffs

A destroyed crate may drop a buff (never the gate's crate): **range** (+1 blast range, 2 up to 5, 15%), **extra bomb** (+1 bomb on the board at once, 1 up to 3, 15%) or **burn** (level 0 up to 2, 10%: the blast cells within that many tiles of the bomb burn that many ticks longer). Walk onto a buff to pick it up; a buff at its max level is used up and does nothing. A bomb keeps the range and burn its owner had when placing it. A new blast destroys buffs lying in its path, buffs never block anything, and a character's buffs are gone when it dies. All buff numbers are in `BUFF_RULES` in `game/environment.py` (v0).

## Training and evaluation (`rl/`)

The final results have their own guides: [docs/REPRODUCE.md](docs/REPRODUCE.md) for PPO and [docs/DQN.md](docs/DQN.md) for DQN. `python experiments/dqn/report.py` rebuilds the DQN vs PPO tables from the saved games, and `python -m rl.plot_ppo_final plot` redraws the PPO figures in [docs/figures/](docs/figures/). Neither needs a trained model.

Install the RL packages (CPU-only torch first, then the rest):

```text
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

From the repository root:

```text
python -m rl.train_tabular --episodes 3000 --seed 0
python -m rl.train_ppo --timesteps 10000 --seed 0
python -m rl.train_dqn --config experiments/dqn/smoke.json --seed 0
python -m rl.evaluate_agent --run runs/<run folder> --opponents random
python -m agents.ladder_eval --games 200 --game-rules
python -m agents.buff_eval --games 200
python -m rl.benchmark_ppo --high-priority
python -m rl.run_ppo_seeds experiments/ppo/smoke.json
python -m rl.run_ppo_seeds --continue runs/<plan folder>
python -m rl.eval_protocol --run runs/<ppo run folder>
python -m rl.plot_ppo runs/<plan folder>
```

`rl.benchmark_ppo` measures how fast PPO trains on this computer and prints the settings and step counts for the long runs. `rl.run_ppo_seeds` trains and evaluates a plan of PPO runs (several seeds) and summarises them with 95% confidence intervals; after a stop, `--continue` finishes only what is left. `experiments/ppo/smoke.json` is a tiny plan (2 seeds of 4,096 steps, about 1.5 minutes on a CPU) that shows the whole runner. `first_runs.json`, `e2_waiting.json` and `curriculum.json` in the same folder are templates: they hold `null` where a value depends on your computer, and they refuse to start until you fill it in. `rl.train_dqn` trains our own DQN; its `smoke.json` takes about a minute, and the four plans of the final DQN chain are in `experiments/dqn/` (commands in [docs/DQN.md](docs/DQN.md)). `rl.eval_protocol` evaluates a PPO or DQN run against all 5 ladder levels, 200 games each, on the evaluation seeds (from 1,000,000; training never plays them). `rl.plot_ppo` draws the learning curves from the evaluation during training.

Training and agent evaluation write a new folder in `runs/` (config, seed, git commit, metrics, model). `rl/config.py` holds every training value (all v0); any script takes `--config overrides.json`. `agents.ladder_eval` checks the opponent ladder, `agents.buff_eval` measures what each buff is worth to the rule bot.

Two reward terms are 0 in v0: `wait` (per WAIT, or a BOMB that places nothing) and `bomb_survived` (per own bomb that broke at least one crate while the agent is alive). Two more are off by default (Task 15): `reward.timeout` (null = off) is paid on the last step of a game that reaches `max_steps` with no outcome, and that step then ends the game as `terminated`, like a loss, so PPO adds no "the game goes on" value to it (evaluation still counts it as a timeout); `reward.bomb_threat` (0 = off) is paid once per bomb the agent places with a living opponent in its blast cross. Their `progress.csv` columns appear only when they are on. `progress.csv` has a `reward_terms/<term>` column per term (the mean per episode that finished in that rollout), plus `reward_terms/total` and `reward_terms/episodes`. `eval_opponents` is the ladder level of the evaluation during training, when it should differ from the training opponents.

Curriculum: `stages` trains the same model against each stage's opponents in turn, each for a fixed number of steps (whole rollouts, adding up to `total_timesteps`). The first stage can be `"idle"`: three training-only bots that always wait, so such a run must set `eval_opponents`. Every stage but the last ends with `checkpoints/stage<k>_<opponents>_<step>.zip`. `experiments/ppo/curriculum.json` is the curriculum plan (idle, noisy25, noisy10, rule); set its `null` values first:

```text
python -m rl.run_ppo_seeds experiments/ppo/curriculum.json
```

Mixed table (Task 16): a stage's `opponents` (or the run's) can also be a list of 1 to 3 ladder levels, one bot each, for example `{"opponents": ["rule", "noisy10", "noisy10"], "timesteps": 499712}`. Each game the bots take random NPC seats (drawn from the game's seed, so the same seed always gives the same seats), and a seat without a bot waits. Such a run must set `eval_opponents`, since the evaluation plays one ladder level. The stage checkpoint is named with the levels joined by `+`, for example `stage1_rule+noisy10+noisy10_999424.zip`.

### Training on the GPU

Training runs on the CPU unless you ask for the GPU (`PPOConfig.device`, `"cpu"` by default). Only training uses the GPU: evaluation and loading a saved model always run on the CPU, whichever device trained it.

Check whether the GPU can be used:

```text
nvidia-smi
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

`nvidia-smi` must list the GPU and its driver, and the Python line must print a CUDA version and `True`. `None` for `torch.version.cuda` means a CPU-only build of torch. To install a CUDA build on Windows, take the exact command from the official selector on [pytorch.org](https://pytorch.org/get-started/locally/) (Stable, Windows, Pip, Python, the CUDA version that suits your driver), run it inside the project's `.venv`, then `pip install -r requirements.txt` again.

Benchmark CPU and GPU (the GPU part runs only when CUDA is available, otherwise it is skipped and says so), then train on the GPU:

```text
python -m rl.benchmark_ppo --high-priority
python -m rl.train_ppo --timesteps 10000 --seed 0 --device cuda
```

In a plan for `rl.run_ppo_seeds`, set `"device": "cuda"` in `config`. Asking for `cuda` when CUDA is not available stops before anything starts, with the checks above. `meta.json` records the device used and the GPU. GPU runs are not bit-identical to CPU runs with the same seed, and not guaranteed bit-identical between reruns on the GPU.

### Continuing training from a saved model

A run can start from the weights and optimizer state of a saved model (`model.zip` or any checkpoint) instead of fresh weights. Every other setting comes from the new run's config, so rewards, `ent_coef`, opponents or stages can change between pieces; only the network sizes (`conv_channels`, `features_dim`, `net_arch_pi`, `net_arch_vf`) must match, which is checked before anything starts. The new run gets its own folder and counts its steps from 0; `meta.json` records the source file, its SHA-256 and the step it was saved at. `env_seed_offset` shifts the seeds of the training games, so the next piece does not replay the same games:

```json
{"init_model": "runs/<run folder>/checkpoints/model_2000000.zip", "env_seed_offset": 1000, "ent_coef": 0.02}
```

```text
python -m rl.train_ppo --config continue.json --seed 0
```

In a plan, `start_from` starts each seed from the same seed's model in an earlier plan folder. `file` is `"model"`, `"latest_checkpoint"`, `{"stage": k}` or `{"step": N}`; a stopped run's checkpoints work too:

```json
"start_from": {"plan_dir": "runs/<plan folder>", "variant": "curriculum", "file": "latest_checkpoint"}
```

Every seed's file is found and checked before the plan starts, `plan.json` records it, and `--continue` restarts from the same file. Paths in a plan file are relative to the repository root. Only load model files from your own runs (or from a teammate you trust): loading one unpickles it, which can run code.

### Danger map and safety filter

Two switches in `env`, both off by default (so a run without them trains exactly as before):

- `danger_obs` (`rl/danger.py`) adds 2 channels to the observation (22 instead of 20): how soon each cell burns, from every bomb on the board with chain reactions and flames still burning (1 = next tick, 0 = no known blast), and a full plane that is 1 when a bomb placed now still leaves a way out. A run with it can't continue a model trained without it, or the other way round.
- `action_mask` (`rl/safety.py`): `"off"`, `"board"` or `"cautious"`. Before each step, every action after which the agent has no way out is masked and the policy only picks among the rest ("shielding", Alshiekh et al. 2018). `"board"` counts the bombs on the board, `"cautious"` also the bombs opponents could drop this tick (the rule bot's own rule). Both use the rule bot's escape check. With the filter on, training uses `MaskablePPO` from sb3-contrib, which must have the same version as stable-baselines3 (`pip install sb3-contrib==<your stable-baselines3 version>`, inside the venv that trains). A masked model only continues another masked run, unless the run sets `"init_model_convert": true` (Task 14): then a filter-trained model can continue without the filter, or a plain one with it. The weights load unchanged; `meta.json` and `plan.json` record `source_algorithm`, `run_algorithm` and `converted`. Expect more self-kills at first when the filter is taken away, because the policy never learned to avoid the moves it hid.

Two variants of a plan, the filter's ablation:

```json
"variants": {
  "danger_filter": {"env": {"danger_obs": true, "action_mask": "cautious"}},
  "danger_only": {"env": {"danger_obs": true}}
}
```

`rl.eval_protocol` (and `rl.evaluate_agent`) play every run with the settings in its `config.json`. `--action-mask` changes only the filter for the evaluation: `off` plays a filter-trained agent without it, and `board` or `cautious` add one to any agent. `eval.json` records the filter used and the one it trained with:

```text
python -m rl.eval_protocol --run runs/<ppo run folder> --action-mask off
```

`trap_bomb` (Task 16, `env`, false by default) sits on top of the filter and needs it on. When BOMB is allowed and the bomb would take away a living opponent's last way out (it could escape before the bomb and can't after it, by the same escape check), BOMB is the only allowed action. `--trap-bomb off` evaluates a trap-trained agent with its filter but without the trap, `--trap-bomb on` adds it; the default `run` uses what it trained with. `eval.json` records `trap_bomb` and `trained_trap_bomb`. The check treats crates as permanent, like the rule bot, so a trapped opponent can still get out when an earlier blast opens a crate.

```text
python -m rl.eval_protocol --run runs/<ppo run folder> --trap-bomb off
```

The filter costs time (it runs the escape search for every action, every tick). Check `time/fps` in `progress.csv` after the first minutes of a run.

## Tests

```text
python -m unittest discover -s tests -v
```

The UI tests are skipped automatically if pygame is not installed.
