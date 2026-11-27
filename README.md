# How Much User History Do Small Language Models Need?

Code, per-user results and figures for the preprint:

> Thilleli Rouas. *How Much User History Do Small Language Models Need? A Controlled Study of Retrieval-Based Personalization up to 3B Parameters.* Université Mouloud Mammeri de Tizi-Ouzou, 2026.

The study measures how much retrieved user history (k profile items) small instruction-tuned models need on three LaMP tasks (LaMP-2, LaMP-3, LaMP-5), with Qwen2.5-0.5B/1.5B/3B-Instruct served by vLLM. Every experiment ran on the free Kaggle tier (2 × NVIDIA T4).

## Repository layout

```
code/         Python modules and analysis scripts
notebooks/    Kaggle notebooks, in run order
results/      Per-user outputs, run metadata and aggregate tables
figures/      The five figures of the paper (PDF)
```

### code/

| File | Role |
|---|---|
| `lamp_lib.py` | Data preparation, prompt building, retrieval and scoring for LaMP |
| `run_model.py` | Runs one model over all conditions with vLLM and writes per-user CSVs |
| `analyze_final.py` | Main analysis: deltas, bootstrap CIs, Holm correction, k\* and n\* |
| `secondary.py` | Secondary metrics and `secondary_table.tex` |
| `pareto_tests.py` | Quality/latency Pareto tests |
| `figures_final.py` | Figures of the paper |

### notebooks/

| Notebook | What it does | Approx. run time on Kaggle T4 × 2 |
|---|---|---|
| `01_full_grid.ipynb` | Full experimental grid. Run it **twice**: first with `PHASE = "full"`, then with `PHASE = "low8"` (complementary run reported in the appendix). | ~5 h 46 min (full) + ~15 min (low8) |
| `03_latency_nocache.ipynb` | Latency measurements without prefix cache | ~52 min |
| `04_figures_tables.ipynb` | CPU only. Runs the analysis scripts and produces every table and figure | a few minutes |

There is no notebook `02`: the second run is notebook `01` with `PHASE = "low8"`. Notebook outputs were cleared before release.

### results/

| Path | Content |
|---|---|
| `per_user/` | One CSV per task × model × condition (117 files): 3 tasks × 3 models × 13 conditions, 500 users each |
| `low8/` | Same structure for the `low8` run (`low8/results/`, `low8/rankings/`, …) |
| `rankings/` | Retrieval rankings, stored as profile-item **indices** only |
| `throughput/`, `logs/` | Throughput measurements and vLLM logs |
| `stats/` | Aggregate tables produced by notebook 04 and used in the paper |
| `sample_ids.json` | IDs of the 500 sampled users per task |
| `selection_stats.json`, `truncation_stats.json` | Sampling and truncation statistics |
| `env.txt`, `report.json` | Software environment and run report |

Conditions (file-name suffixes): `k0`, `bm25_k{1,2,4,8,16}`, `ctr_k{1,2,4,8,16}`, `sum`, `sum_bm25_k1`. See the paper for their exact definitions.

Per-user CSV columns include `task, model, engine, condition, retriever, k, user_id, raw_output, prediction, valid, score` and token counts.

## What is not in this repository

- **LaMP data.** Inputs, user profiles and gold outputs are not redistributed. The `gold` column was removed from the per-user CSVs; the `score` column is enough to reproduce every statistic in the paper. To recompute scores, download LaMP from the official release (https://lamp-benchmark.github.io) and join on `user_id`.
- **Model weights.** They are downloaded from Hugging Face at run time. Note that Qwen2.5-3B-Instruct is distributed under the Qwen Research License, which differs from the licence of the 0.5B and 1.5B models.

## Reproducing the results

1. Get the LaMP data (see above) and attach it to a Kaggle notebook with GPU T4 × 2.
2. Run `01_full_grid.ipynb` with `PHASE = "full"`, then with `PHASE = "low8"`.
3. Run `03_latency_nocache.ipynb`.
4. Run `04_figures_tables.ipynb` to regenerate `results/stats/` and `figures/`.

To regenerate only the tables and figures from the released results, step 4 is enough.

## Licence

- Code (`code/`, `notebooks/`): MIT, see `LICENSE`.
- Results and figures (`results/`, `figures/`): CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).

## Citation

```bibtex
@misc{rouas2026history,
  author = {Rouas, Thilleli},
  title  = {How Much User History Do Small Language Models Need? A Controlled Study of Retrieval-Based Personalization up to 3B Parameters},
  year   = {2026},
  note   = {Preprint, HAL Id: hal-05885875},
  url    = {https://hal.science/hal-05885875}
}
```

## Contact

Thilleli Rouas
thilleli.rouas@fgei.ummto.dz
