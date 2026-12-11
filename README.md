# Scene recommendation in smart homes: counterfactual replay

Code and results for the article **"Context-Aware Scene Recommendation in Smart Homes:
A Counterfactual Replay Evaluation"** (IEEE Open Journal of the Computer Society).

This repository contains the code that extracts scenes from the CASAS actuator logs,
builds the candidate catalogue, runs the prequential counterfactual replay with eight
models, and reproduces the tables, statistical tests and sensitivity analyses of the
article.

Author: Isaque Santana Copque.

## Structure

| File | Content |
|---|---|
| `cenas.py` | Log loading, burst and scene extraction (δ = 120 s), canonical catalogue (τ = 0.1, minimum support 5) and permutation test |
| `replay.py` | Prequential replay runner: context read at t0 − ε, 90-day sliding training window, active-scene filter and metrics |
| `modelos.py` | CC-XGBoost, LSTM, FP-Growth, ContextPopular, Markov-1, LastScene, MostPopular and Random, plus the hyperparameter search |
| `estatistica.py` | Paired Wilcoxon with Holm correction, Cliff's δ, Friedman with Nemenyi and day-level bootstrap |
| `estabilidade.py` | Monthly HR@5, structural ceiling and HR@5/ceiling ratio |
| `ablacao.py` | Context ablation and parameter sensitivity |
| `varreduras.py` | Sensitivity to the catalogue threshold τ (8 models) and to the LSTM look-back window |
| `executar_replay.py` | Main replay: writes `resultados/replay.csv` |
| `executar_ablacao.py` | Ablations and sensitivity analyses: writes the ablation and sensitivity CSVs |
| `executar_analises.py` | Statistical tests and temporal analysis from `replay.csv` |
| `exportar_catalogo.py` | Exports the scene catalogue and the decision points to CSV, and checks them against `replay.csv` |
| `resultados/` | CSV files with the results reported in the article |
| `requirements.txt` | Dependencies |

## Installation

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Data

Download the annotated logs of households HH113 and HH115 from the public CASAS
repository. Arrange them as follows:

```
CASAS_HH_Single_Resident/
├── hh113/hh113/hh113.ann.txt
└── hh115/hh115/hh115.ann.txt
```

Point the code to this folder with an environment variable (default:
`dados/CASAS_HH_Single_Resident`):

```
set CASAS_DIR=...
```

## How to reproduce

From the repository folder:

```
python executar_replay.py           # 1. main replay -> resultados/replay.csv
python executar_analises.py         # 2. statistical tests and temporal stability
python executar_ablacao.py          # 3. ablations and sensitivity analyses
python varreduras.py --casa HH113   # 4. sweep over tau and the LSTM window
python varreduras.py --casa HH115
python varreduras.py --resumo
python exportar_catalogo.py         # 5. scene catalogue and decision points (CSV)
```

Step 2 only needs `resultados/replay.csv`, which is included in the repository, so
the statistical tables can be checked without running the replay.

`executar_replay.py` uses the frozen hyperparameters (CC-XGBoost: depth 7, 300 trees,
learning rate 0.05; LSTM: 512 units, dropout 0.1, 8 epochs; FP-Growth: support 0.05).
Use `--buscar` to repeat the search on the warm-up period.

## Included results (`resultados/`)

| File | Content |
|---|---|
| `replay.csv` | One record per decision point and model, in both households: timestamp, rank of the executed scene, hits, catalogue size and whether the scene was attainable |
| `catalogo_HH113.csv`, `catalogo_HH115.csv` | Scene catalogue of each household: scene id, items (`device=state`), origin (warm-up or replay), admission time and support at admission, and number of decision points matched |
| `pontos_decisao_HH113.csv`, `pontos_decisao_HH115.csv` | Decision points: timestamp, executed scene (items), matched catalogue scene, Jaccard distance, and the labels `no_catalogo`, `filtrou_alvo` and `alcancavel` that define the structural ceiling |
| `ablacao_nivel1.csv`, `ablacao_nivel2.csv` | Ablation results |
| `sensibilidade_delta.csv`, `sensibilidade_lstm.csv` | Sensitivity to δ and to the LSTM capacity |
| `varreduras/varredura_tau.csv`, `varreduras/varredura_janela_lstm.csv` | Summaries of the τ and LSTM-window sweeps |

## License

- **Code** (all `.py` files): MIT License, see [`LICENSE`](LICENSE).
- **Data** (everything under `resultados/`): Creative Commons Attribution 4.0
  International, see [`LICENSE-DATA`](LICENSE-DATA). These files are derived from the
  CASAS datasets, which are also CC BY 4.0, so reuse must credit both this work and
  the CASAS dataset.
