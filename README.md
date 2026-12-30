# Tier-level allocation of ordering authority between AI agents and human planners: a simulation study of a four-echelon supply chain

Code, data and results for the paper "Tier-level allocation of ordering authority between AI agents and human planners: a simulation study of a four-echelon supply chain". All code, data and results are in the `repo` folder. Run every command from inside it (`cd repo`).

## Folders

| Folder or file | What it holds |
|---|---|
| `sim/` | The simulation: `beergame.py` (four-tier beer game), `delegation.py` (AI agent, planner, autonomy modes A/P/H/G, twin gate), `network.py` (three-retailer network) |
| `run_v2_a.py` | Experiments E1 (81-design factorial) and E2 (twin gate) |
| `run_v2_b.py` | Experiments E3 to E5 (robustness), E6 (real demand and network) and E7 (planner variants) |
| `analysis_e8.py` | Table 13, Figure 5 and the paired tests for the language-model run (E8); replays every game from `llm/llm_cache_qwen2_5_7b.jsonl` |
| `llm/check_raw_replies.py` | Sends seven recorded prompts to Qwen again and prints its raw replies |
| `run_v2_c.py`, `analysis_e9.py` | Experiment E9 (sensitivity to the assumed settings, Appendix C) and its Tables C1 and C2 (`T16_sensitivity_v2.csv`) |
| `who_decided.py` | Table 9: how often the agent, the reviewing planner or a joint decision made the order |
| `analysis_v2.py` | Builds result tables T1 to T12 from the run files, including the Holm correction |
| `data/` | SupplyGraph daily sales orders (Wasi et al. 2024), nine products, each scaled to mean 1; see `data/NOTICE.md` for its licence (LGPL-2.1) and the changes made |
| `results/runs/` | Raw results of every run used in the paper, gzip-compressed (`.csv.gz`) to stay within GitHub's file limit; `pandas.read_csv` opens them directly, and 7-Zip or `gunzip` unpacks them |
| `results/tables/` | Result tables (T1 to T17) and the planner calibration grid |
| `results/figures/` | Figures of the paper |
| `review/` | Web of Science records, screening decisions and coded included studies of the literature review |
| `llm/` | Experiment E8: a language model in place of the rule-based agent; see `llm/README.md` |

## Requirements

Python 3.10 or later (tested with 3.10, 3.13 and on Windows) with `numpy`, `pandas`, `scipy` and `statsmodels` (and `anthropic` only for the language-model run through the Anthropic interface):

```
pip install -r requirements.txt
```

Appendix B of the paper describes the model, the random seeds, the data preparation and the language-model prompts in full.

## Steps

Run every command from this folder.

1. Check that the simulator reproduces the paper (about a minute, no API calls):

```
cd llm
python llm_agent_experiment.py --dry-run --out dryrun_check.csv
python verify_setup.py
cd ..
```

It must print PASS.

2. Run the language-model experiment E8 (see `llm/README.md` for Ollama, which is free, or the Anthropic API) and keep `llm/E8_llm_runs.csv`.

3. Optional, to reproduce all results of the paper from scratch (about 15 minutes on a laptop):

```
python run_v2_a.py
python run_v2_b.py
python analysis_v2.py
python run_v2_c.py 1
python run_v2_c.py 2
python analysis_e9.py
```

The new run files and tables are written to this folder; compare them with `results/runs/` (for example `pd.read_csv('results/runs/E1_factorial_runs_v2.csv.gz')`) and `results/tables/`. All runs use fixed seeds, so the numbers should match exactly.

## Settings used in the paper

Planner: Sterman (1989) anchoring-and-adjustment rule with θ = 0.36, α = 0.26, β = 0.34, S′ = 17, decision noise standard deviation 4.0 cases and no parameter spread (fitted to Sterman's players; see `results/tables/calibration_grid_fixed_target_v2.csv`). Agent: APIOBPCS with Ta = 8, Ti = Tw = 4. Holding cost 0.5, backlog cost 1.0 per case per week, 52 weeks, 100 replications with common random numbers.

## Licence

The code is released under the MIT licence (see `LICENSE`). The demand data in `data/` keep the LGPL-2.1 licence of the SupplyGraph dataset (see `data/NOTICE.md`).
