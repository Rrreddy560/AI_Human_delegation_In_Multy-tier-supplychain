# Experiment E8: language-model agents

This folder runs the beer-game experiments again with a language model in place of the rule-based
agent. Nothing else changes: same planner, delegation modes, demand series, seeds and costs as E1,
so each run can be compared with its E1 twin.

## What you need

- Python 3.9 or later, then `pip install anthropic numpy pandas`
- An Anthropic API key, set in your own shell: `export ANTHROPIC_API_KEY=...` (Windows PowerShell:
  `$env:ANTHROPIC_API_KEY="..."`). The script reads it from the environment and does not write it
  anywhere. Do not paste the key into the chat or into the script.
- Keep this folder next to the `sim` folder (the script imports `../sim/delegation.py`).

## Run

```
python llm_agent_experiment.py --dry-run --reps 1     # check set-up, no API calls, a few seconds
python llm_agent_experiment.py                        # the full run
```

The full run is 7 designs (AAAA, PPPP, HHHH, PAAA, AAAP, AAPP, APHH) x 3 scenarios (stationary,
step, shock) x 10 replications = 210 games. Each game is 52 weeks with one model call per tier per
week, so about 43,700 calls in all, with 10 calls in flight at a time. Default model:
`claude-haiku-5-5`, temperature 0, at most 16 output tokens a call. Check current prices before
you start; input is roughly 250 tokens a call, so about 11 million input tokens in total.

If the run stops (network, rate limit, closing the laptop), start it again with the same command.
Finished games are skipped, and every model answer is cached in `llm_cache_<model>.jsonl`, so no
call is paid for twice.

Another model: `--model <model id>`. Each model gets its own rows (column `model`) and cache.

## Check your set-up first (free, about a minute)

```
python llm_agent_experiment.py --dry-run --out dryrun_check.csv
python verify_setup.py
```

The dry run plays all 210 games with the paper's rule-based agent in place of the language
model. `verify_setup.py` compares every cost with `expected_dryrun.csv`, which holds the paper's
results for the same games. It must print PASS before you start a real run. FAIL means your
`sim/delegation.py` is not the latest copy.

## Free option: a local model with Ollama

No key and no cost; the model runs on your own computer.

1. Install Ollama from https://ollama.com and open it.
2. Download a model once: `ollama pull qwen2.5:7b` (about 4.7 GB). `llama3.1:8b` also works.
3. Run:

```
python llm_agent_experiment.py --backend ollama --model qwen2.5:7b --reps 1 --workers 2   # trial
python llm_agent_experiment.py --backend ollama --model qwen2.5:7b --workers 2            # full
```

How long it takes depends on your hardware. With a GPU (or an Apple M-series Mac) a 7-8B model
answers in roughly 0.2-1 s per call, so the full 43,700 calls take about 3-12 hours. On a laptop
CPU alone it can take a day or more; then run fewer replications first (`--reps 3`) and add the
rest later with `--reps 10`, which skips games already done. Raise `--workers` only if Ollama
is set to answer several requests at once (environment variable OLLAMA_NUM_PARALLEL).

A model that is not instruction-tuned, or one that "thinks" at length, may not give a bare
number; the final line reports how many answers had no number. If that count is more than a few
per cent, use another model.

You can run both: each model gets its own rows (column `model`), so Haiku and a local model can
be compared in the paper.

## What to send back

Upload `E8_llm_runs.csv` to the chat. The last line printed by the script (number of calls, tokens
and unreadable answers) is also useful; please paste it.

## What the agent sees

Each week, for its own tier only: week number, stock on hand, backlog, the order just received,
goods in the supply line and its own last four orders. The system prompt gives the cost per case
of stock and of backlog and the lead time. It must answer with one number; an answer with no
number is counted as an order of zero and reported in the final line.
