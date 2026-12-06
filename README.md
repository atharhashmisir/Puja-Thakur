# CSRL-CSC: Carbon- and SLA-aware VM consolidation

Code, results and figures for the paper **"Carbon- and SLA-Aware Dynamic VM Consolidation in Cloud Data Centers: A Hybrid Cuckoo Search and Reinforcement Learning Approach Evaluated on Real Workload Traces"** (CSRL-CSC) by Puja Thakur, Arvind Kumar and Jagpreet Sidhu.

CSRL-CSC runs once per time slot. Cuckoo Search proposes a short list of VM placement plans, and a Double DQN agent picks one of them (or "do not migrate now"). Carbon intensity enters both the Cuckoo Search fitness and the agent's state and reward.

## Repository layout

| Folder | Content |
|---|---|
| `code/sim.py` | Simulator, baselines (NPA, THR-MMT, LR-MMT), CS-only, DQN-only and CSRL-CSC agents |
| `code/run_all.py` | Runs all experiments and writes `results/results.pkl` |
| `code/analysis.py` | Builds the tables, significance tests (`results/tables.json`) and Figures 4 to 10 |
| `code/diagrams.py` | Draws Figures 1 to 3 |
| `data/` | `tpds-2012-workload.csv`: PlanetLab (CoMon) traces, 100 simulations x 288 time frames. Columns: Simulation ID, VM ID, Time Frame, CPU Frequency, Utilization |
| `results/` | Raw per-simulation results (`results.pkl`), table values (`tables.json`), run logs |
| `figures/` | `fig1.png` to `fig10.png`, numbered as in the paper |

Train simulations: 0 to 19. Test simulations: 60 to 99.

## How to reproduce

```bash
pip install -r requirements.txt

# 1. Run all experiments (resumes from results/results.pkl if it exists).
#    Optional argument: path to the workload CSV.
python code/run_all.py

# 2. Tables, tests and Figures 4-10
python code/analysis.py

# 3. Figures 1-3 (block diagrams)
python code/diagrams.py
```

Step 1 is slow (the logs in `results/` show the original timings). To only regenerate tables and figures from the stored results, run steps 2 and 3.

## Figure to script map

| Figures | Script |
|---|---|
| 1, 2, 3 | `code/diagrams.py` |
| 4 to 10 | `code/analysis.py` |

## Notes

* The carbon intensity values (Scenarios S1, S2, S3) are assumptions defined in the paper (Section 5.3). They are not grid measurements.
* The Google Cluster Trace was **not** used.
* `results/results.pkl` is a Python pickle. Only load pickle files you trust; this one was produced by `code/run_all.py`.
* The workload CSV comes from the public PlanetLab (CoMon) traces released with Beloglazov and Buyya (reference [9] in the paper). Please check the original source for its terms of use.

## Citation

If you use this code, please cite the paper (details to be added after publication).

## License

Code is released under the MIT License (see `LICENSE`).
