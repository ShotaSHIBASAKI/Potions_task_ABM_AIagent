# Agent-based model of the potion task with an idealised AI agent

Code and results for an agent-based simulation of the potion task (Derex & Boyd 2016) extended with an AI agent.
The simulation examines how the AI usage rate q, the recommendation policy and the social network structure affect cumulative cultural evolution, measured as whether and when agents reach crossover.

The code is a modified copy of the student's thesis code (`卒論_コードと結果/Code`); the original folder was not changed.
The base model is the public code of Moser & Smaldino (2023) (CC0).

## Folder structure

```
abm_v2/
├── README.md
├── requirements.txt          # Package versions used for the simulation
├── venv/                     # Python 3.13 virtual environment
└── Code/
    ├── Model.py              # The model
    ├── scripts/
    │   └── BatchRunner.py    # Runs all conditions in a config file and saves a CSV
    ├── notebooks/
    │   ├── Fig1_random_graph.ipynb           # Fig 1 (bar and box plots)
    │   └── Fig1_random_graph_heatmap.ipynb   # Figs 1-4 and Fig S1
    ├── configs/
    │   ├── config_main.yaml  # Main conditions (44,800 runs)
    │   └── config_test.yaml  # Quick check (120 runs, about 10 s)
    └── Results/
        └── ai_ideal_n400_20261216_141254.csv   # Main results
└── Figures/                  # Figures made by the notebooks (PNG and PDF)
```

## Model

### Base structure (unchanged from the original model)
- There are 25 agents. Each agent sits on a node of a static network that does not change during a run.
- Basic ingredients are a1-a3 and b1-b3. Potions come in two trajectories (a, b), each with levels 1-4.
- Recipes: 1a = a1+a2+a3, 1b = b1+b2+b3, 2a = 1a+a1+b2, 2b = 1b+a2+a3, 3a = 2a+b2+a3, 3b = 2b+b1+a2, 4a = 3a+3b+2a, 4b = 3b+3a+2b.
- In each step, every agent acts once, in random order.
- Trading: an agent picks one neighbour as a partner and puts 1-2 of its own items and the partner's items (3 in total) on the table, chosen with probability proportional to item weights. If the three items match a recipe, the potion is made.
- A new potion is given to the partner and to the neighbours of both agents (one-to-many diffusion). Items are never lost, and a received potion is not forwarded further.
- **Crossover** is the first level-4 potion (4a or 4b). It requires one agent to hold 3a, 3b and 2a (or 2b) in its own inventory.

### Added in this study: the AI agent
- In each action, an agent consults the AI with probability q and trades with a neighbour with probability 1 - q.
- The AI's recommendation is always correct (accuracy 100%), an idealised AI. Fixed trajectories and accuracy tiers are not used.
- The agent can make the recommended potion only if it already holds all three ingredients. Otherwise the action has no effect.
- A potion made with the AI is given only to the agent's neighbours (there is no trading partner).
- Two recommendation policies:
  - **Policy A (individual-based)**: recommend the next level of the trajectory in which the agent is more advanced (ties are broken at random).
  - **Policy B (population-based)**: choose the trajectory held by more agents in the population (an agent holds a trajectory if it has at least one potion of it; ties are broken at random) and recommend one level above the agent's own level in that trajectory.
  - Under both policies, if the agent already holds the recommended potion, the action has no effect.
  - At q = 0 the policy has no effect, but q = 0 is run separately for each policy.

### Networks
| Type | Definition |
|---|---|
| `ring` | Cycle of 25 nodes (degree 2) |
| `caveman` | Five cliques of five agents, linked in a ring by one edge between cliques (`networkx.connected_caveman_graph`) |
| `random` | Erdős–Rényi graph G(25, p), **redrawn until connected**, with p = 1/6, 1/3, 1/2, 2/3, 5/6, 1 (p = 1 is the complete graph). Each run draws its own graph. |

The number of rejected (disconnected) graphs is recorded in `GraphRejections`.

### Stopping rule
- A run stops after the step in which crossover occurs.
- Otherwise it stops at 1000 steps.

## Running the simulation

```bash
cd Code/scripts
../../venv/bin/python BatchRunner.py --config ../configs/config_test.yaml   # quick check (about 10 s)
../../venv/bin/python BatchRunner.py --config ../configs/config_main.yaml   # main run (about 17 min, parallel)
```

- The CSV is saved to `output.directory` in the config (default `Code/Results/`) as `<name>_<timestamp>.csv`. Results are appended every 2,000 runs, so completed runs survive an interruption.
- The number of worker processes can be set with `--workers` (default: number of CPUs minus 1).
- `prob_edge` in the config accepts numbers or fraction strings such as `"1/6"`.

### Main config (`config_main.yaml`)
| Key | Value | Meaning |
|---|---|---|
| `experiment.iterations` | 400 | Runs per condition |
| `experiment.max_steps` | 1000 | Step limit |
| `experiment.base_seed` | 20261216 | Base seed (the seed of the i-th run is base_seed + i) |
| `num_agents` | 25 | Number of agents |
| `q` | 0, 0.1, 0.25, 0.5, 0.75, 0.9, 1 | AI usage rate |
| `policy` | A, B | Recommendation policy |
| `networks` | ring, caveman (5×5), random (six values of p) | Networks |

The design is 8 networks × 7 values of q × 2 policies = 112 conditions, with 400 runs each, for **44,800 runs** in total.

## Source code

### `Code/Model.py`
| Name | Role |
|---|---|
| `RECIPES`, `RECIPE_BY_SET` | Recipe table and a lookup from a set of three items to a potion |
| `BASE_WEIGHTS`, `POTION_WEIGHT` | Trading weights (6-10 for basic ingredients; 48 / 109 / 188 / 358 for potions of level 1-4) |
| `build_graph()` | Builds the network (random graphs are redrawn until connected) |
| `NetworkModel` | The model. Has `step()`, `holdings_code()` and `results()` |
| `Traders` | The agent: `trade` / `combine` (trading), `recommend_individual` (Policy A), `recommend_population` (Policy B), `use_ai`, `step` |

Four random number generators are used: Python's `random`, NumPy's global generator, the graph generator and Mesa's scheduler.
Giving them the same seed makes their streams correlated, so four independent seeds are derived from the run's seed with `numpy.random.SeedSequence`. The same seed always reproduces the same run.

### `Code/scripts/BatchRunner.py`
Reads the YAML file, lists the conditions (network × policy × q × run), assigns each run its own seed, runs them in parallel and writes one row per run to a CSV.

## Results (`Code/Results/`)

`ai_ideal_n400_20261216_141254.csv`: 44,800 rows (one row per run) × 25 columns, about 6 MB, UTF-8 with a header row.

### Columns

**Conditions**
| Column | Content |
|---|---|
| `Run` | Run index within the condition (0-399) |
| `network_type` | `ring`, `caveman` or `random` |
| `NumAgents` | Number of agents (25) |
| `ProbEdge` | Edge probability p of the random graph; empty for other networks |
| `CliqueNum`, `CliqueSize` | Number and size of cliques (5, 5) for caveman; empty for other networks |
| `Q` | AI usage rate |
| `Policy` | `A` (individual-based) or `B` (population-based) |
| `Seed` | Random seed of the run (unique for every run) |

**Outcomes**
| Column | Content |
|---|---|
| `Step` | Step at which crossover occurred, or 1000 if it did not occur |
| `Crossover` | 1 if crossover occurred within 1000 steps, 0 otherwise |
| `GraphRejections` | Number of disconnected random graphs rejected before a connected one was found (0 for ring and caveman) |
| `Holdings` | Potions held by every agent at the end of the run (see below) |
| `StepLevel1`-`StepLevel4` | First step at which a potion of that level (either trajectory) was made; empty if never made |
| `First_1a`-`First_4b` | First step at which each potion was made; empty if never made |

- Steps are counted from 1. `First_*` is the step in which any agent first made the potion (with or without the AI), not the step at which it reached other agents.
- In runs with crossover, `Step` equals the smaller of `First_4a` and `First_4b`.
- Only potions are recorded, because all agents start with all basic ingredients.

### Reading `Holdings`
`Holdings` is a hex string with two hex digits (one byte) per agent, in agent-id order, so 50 characters for 25 agents.
Bit i of a byte (bit 0 is the least significant) is 1 if the agent holds the i-th potion of

`['1a', '2a', '3a', '4a', '1b', '2b', '3b', '4b']`

For example, `07` means the agent holds 1a, 2a and 3a, and `70` means it holds 1b, 2b and 3b.

The state is taken at the end of the last step of the run: the crossover step in runs with crossover, step 1000 otherwise.

Example in Python:

```python
import pandas as pd

ORDER = ['1a', '2a', '3a', '4a', '1b', '2b', '3b', '4b']
df = pd.read_csv('Code/Results/ai_ideal_n400_20261216_141254.csv', dtype={'Holdings': str})

def decode(code):
    """Return a list (one entry per agent) of sets of held potions."""
    agents = [int(code[i:i + 2], 16) for i in range(0, len(code), 2)]
    return [{p for i, p in enumerate(ORDER) if byte >> i & 1} for byte in agents]

held = decode(df.loc[0, 'Holdings'])
```

**Note**: read `Holdings` as a string (`dtype={'Holdings': str}`). Otherwise strings made only of digits may be parsed as numbers and lose leading zeros.

### Checks performed
- Every one of the 112 conditions has exactly 400 runs.
- All 44,800 seeds are different.
- `Step` is at most 1000 and is consistent with `Crossover` and `First_4a` / `First_4b`.
- The same seed reproduces the same result.
- The crossover rate at q = 0 agrees with the student's original code within sampling error:

| Network | Crossover rate at q = 0 (this code) | Original code (student's results) |
|---|---|---|
| Complete graph (p = 1) | 0.600 (3000 runs) | 0.588 (3000 runs, rerun under the same conditions) |
| Ring | 0.970 (1500 runs) | 0.969 (800 runs) |
| Caveman | 0.924 (1500 runs) | 0.926 (800 runs) |

## Changes from the original code

- The AI recommendation is always correct (accuracy 100%). Fixed trajectories and the three accuracy tiers were removed.
- The three model files (Random / Caveman / Ring) were merged into `Code/Model.py`.
- Random graphs are redrawn until a connected one is obtained.
- The random seed of every run is recorded, and the same seed gives the same result.
- The first step at which each potion was made and the potions held by every agent at the end of the run are recorded.
- `change_link`, `prob_diff` (fixed in this study), DataCollector, NetworkGrid and Mesa's BatchRunner are no longer used.
- q and the edge probability are given as probabilities from 0 to 1 (the original used percentages).
- The analysis scripts of the thesis (logistic regression, plotting, etc.) are not included in this copy.

## Environment

Python 3.13.3 with the packages in `requirements.txt` (mesa 0.8.9, networkx 3.7, numpy 2.5.5, pandas 3.1.2, pyyaml 6.0.5, tqdm 4.70.2).
The student's environment was different (Python 3.14, numpy 2.4.4, networkx 3.6.1, pandas 3.0.2), but the q = 0 results agree with the original code.
The notebooks need `matplotlib` and Jupyter (`ipykernel`, `nbconvert`), which are listed in `requirements.txt`. Register the kernel with `venv/bin/python -m ipykernel install --user --name abm_v2`.

```bash
python3.13 -m venv venv
venv/bin/pip install -r requirements.txt
```
