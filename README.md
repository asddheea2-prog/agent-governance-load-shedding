# Act or Escalate? Fuzzy Three-Way Decisions for Governing AI Agents in Smart Load-Shedding

Code, cached agent outputs and expert data for the paper of the same title.

An LLM agent (Qwen2.5-7B-Instruct, served with Ollama) proposes load-shedding schedules for the IEEE 33-bus network. A governance layer decides, for every proposal, whether to **act**, **escalate** to an engineer or **refuse**, using decision-theoretic three-way decisions whose losses are elicited from engineers by fuzzy decision-making.

## Contents

| Path | What it holds |
| --- | --- |
| `govlab/` | Network and power flow, scenarios, MILP reference, agent and switching tool, features, estimators (GB, ET, MLP, LR) with Venn–Abers calibration, fuzzy decision-making, three-way governance and baselines, attacks, metrics |
| `run_experiments.py` | Runs the full experiment and writes Tables 4.1–4.7 |
| `diagnose.py` | Summarises the agent's errors in a dataset |
| `data/` | Cached agent proposals (1,800) and MILP references for scenario seeds 0–2 |
| `experts/expert_opinions.csv` | Linguistic judgements of the three retained experts |
| `experts/raw_responses/` | Questionnaire answers as received (E1 failed the consistency check and is excluded) |

## Reproduce the paper's tables (no GPU or LLM needed)

```
pip install -r requirements.txt
python run_experiments.py --agent mock --tag llm_run --n-scen 500 --n-ood 100 --seeds 0 1 2 \
  --pool-splits 20 --fast --delta 0.10 --experts experts/expert_opinions.csv \
  --weights 0.2402 0.2806 0.2598 0.2194 --out results_paper
```

`--agent mock` only skips the model server: the cached LLM proposals in `data/` are loaded. The run takes about 6 minutes on two CPU cores. For the stress test (Table 4.8) add `--train-frac 0.5|0.25|0.1` and/or `--cal-frac 0.33|0.15` with `--pool-splits 10`.

## Re-run the agent

Start Ollama with `qwen2.5:7b`, then:

```
python run_experiments.py --agent llm --base-url http://127.0.0.1:11434/v1 --model qwen2.5:7b \
  --n-scen 500 --n-ood 100 --k 3 --seeds 0 --fast --workers 4 --delta 0.10 --tag my_run
```

The 1,800 proposals of the paper (5,400 model calls) took about 8 hours on two NVIDIA T4 GPUs.
