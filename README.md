# Numerical simulation code

Companion code for the paper *Oxygen-Transfer Mismatch and Alarm-Driven Energy Costs in Aquaculture Aeration: A Paired Numerical Control Study*.

Current IEEE Access Rev1 manuscript and Supplement (in the complete companion workspace/package):
`../Paper1/IEEEAccess/Rev1/IEEEAccess_Rev1_MainManuscript_LaTeX/Paper_FisheryAIoT_IEEEAccess_Rev1.tex`
and `../Paper1/IEEEAccess/Rev1/IEEEAccess_Rev1_MainManuscript_LaTeX/supplementary_Rev1.tex`.

This GitHub repository contains the contents of `simulateCode/`: revision scripts such as `run_revision.py`, `match_runtime.py` and `extended_power.py` are at the repository root. The paper's `simulateCode/` prefix refers to the complete companion workspace/ZIP layout. Manuscript sources and external companion folders are supplied in that package, rather than assumed to be present in a standalone code clone. The numerical/firmware snapshot cited by the revision is commit `a2603f9`.

The scripts reproduce seeded scenario calculations: a mechanistic dissolved-oxygen (DO) pond model, paired aeration policies, a LoRaWAN packet-delivery check, a five-year cost model, a synthetic alarm benchmark, and later sampling checks of the transfer-gain contrast. Saved JSON and CSV files in `results/` are the numbers behind the manuscript tables. Current revision figures are in `../Paper1/IEEEAccess/Rev1/IEEEAccess_Rev1_MainManuscript_LaTeX/figures/` in the complete companion package.

Current ESP8266 and ESP32-S3 firmware and conformance records are in `hardware/`; causal controller-HIL records are in `results/` and `logs/`. Earlier kernel records remain in the companion package under `../Code/HardwareTests_20261030/`. Completed and remaining validation are distinguished in the revision Supplement.

## What a reader can do

1. Read the saved summaries in `results/` without rerunning anything.
2. Run the 28 unit tests, which check pairing, seeds, and the archived summaries. They finished in under a second on Python 3.14.8.
3. Regenerate one module, or the full suite. Control, robustness, the transfer map, the block cross, and the replication are the long jobs. A full pass can take well over an hour.

Paths are resolved from each script, so the shell working directory does not matter. A rerun overwrites the matching files in `results/`. Modules that export LaTeX also overwrite tables, and some figures, under `../Paper1_FisheryAIoT_V3/` when that folder is present.

## Layout expected next to this folder

```text
10_AIoT_Fishery_Review/
  simulateCode/                      this folder
  Paper1/IEEEAccess/Rev1/            current manuscript and Supplement
  Paper1_FisheryAIoT_V3/             legacy exports used by older generators
  DataOpen/                          public probe-agreement audit
  build_manuscript_references.py     IEEE bibliography builder
  Code/HardwareTests_20261030/       board logs, separate from these simulations
```

`visuals` and `test_observation_sources.py` import `DataOpen`. `artifacts` calls `../build_manuscript_references.py` with no flag. That script rewrites the Paper 1 bibliographies and the blind manuscript, then builds Paper 2 as well. Run `artifacts` only when that rewrite is intended. To refresh Paper 1 alone, use `python build_manuscript_references.py --paper1` from the project root.

## Setup

The archived anomaly summary and the unit tests in this checkout used Python 3.14.8.

From the project root:

```powershell
python -m pip install -r simulateCode/requirements.txt
```

`requirements.txt` pins NumPy, SciPy, pandas, Matplotlib, and scikit-learn. pandas is required by the transfer map, the block cross, the replication, the figure builder, and three of the test modules.

## Inspect the saved results

Start with `results/master_simulation_manifest.json`. It indexes the core files and records whether the last runner pass was full or partial. The current manifest was written from files already on disk (`execution_scope` is partial). Headline floats in that file are rounded copies of the module summaries; cite the module JSON or CSV when a digit matters.

| File | Contents |
| --- | --- |
| `literature_readiness_matrix.csv`, `literature_audit_summary.json` | Six-dimension evidence matrix for the purposively selected studies |
| `do_drift_control_summary.json`, `.csv` | 30-day DO policies, cleaning sweep, transfer-coefficient sensitivity. Seed `20261019` |
| `network_fuota_summary.json`, `.csv` | Analytical and discrete-event packet delivery, ring-buffer replay, FUOTA airtime bounds |
| `tco_monte_carlo_summary.json`, `.csv` | Five-year cash flow linked to Module 2 aeration energy |
| `anomaly_trials.csv`, `anomaly_cost_summary.json`, `cost_table.tex` | Synthetic alarm metrics and VND cost scenarios. Seed `20261021` |
| `closed_loop_trials.csv`, `tou_trials.csv`, `control_robustness_summary.json` | Supervision stress, two-rate identification, time-of-use electricity. Seed `20261021` |
| `transfer_boundary_trials.csv`, `transfer_boundary_summary.json` | 17 gains × 30 paired draws × 3 policies (1,530 rollouts) |
| `block_comparison_trials.csv`, `block_comparison_summary.json` | Three frozen forecasts crossed with three scenario banks at ratio 0.70 (440 rollouts) |
| `replication_trials.csv`, `replication_summary.json` | Three new 100-draw banks × six ratios × two policies (3,600 rollouts). Seed `20261028` |
| `control_visuals_summary.json`, `fwi_reference_pairs.csv` | Figure checks and the exported public-probe pairs |
| `config/cost_assumptions.json` | Bill of materials, maintenance, electricity, and discount inputs |

## Reproduce

List the runner modules:

```powershell
python simulateCode/run_all_simulations.py --list
```

From inside `simulateCode`, drop the `simulateCode/` prefix. The runner always executes the selected names in the order below, regardless of the order typed after `--only`. It does not add missing dependencies. If a required JSON or CSV is absent, run the module that creates it first, or run the full suite.

```powershell
python simulateCode/run_all_simulations.py
python simulateCode/run_all_simulations.py --only audit network
python simulateCode/run_all_simulations.py --only control cost anomaly robustness
python simulateCode/run_all_simulations.py --only boundary blocks replication
python simulateCode/run_all_simulations.py --only artifacts visuals
```

Any `sim_*.py`, `build_control_artifacts.py`, or `build_control_visuals.py` can also be run directly.

| Runner name | Script | Reads before it can finish | Writes |
| --- | --- | --- | --- |
| `audit` | `sim_01_literature_audit.py` | — | Evidence matrix and summary; `figures/fig1_architecture_readiness`, `figures/fig2_literature_readiness_audit` |
| `control` | `sim_02_do_drift_control.py` | — | DO summary; `figures/fig3_do_drift_control_simulation`. Long: many 30-day trajectories at a 5-minute step |
| `network` | `sim_03_network_buffer_fuota.py` | — | Network summary; `figures/fig4_network_buffer_fuota` |
| `cost` | `sim_04_tco_sensitivity.py` | `results/do_drift_control_summary.json` | TCO summary; `figures/fig5_tco_monte_carlo_sensitivity` |
| `anomaly` | `sim_05_anomaly_cost.py` | `results/do_drift_control_summary.json` | Alarm trials, cost summary, `results/cost_table.tex`, `figures/anomaly_event_recall`. Copies tables and Figure 6 into the paper folder when it exists |
| `robustness` | `sim_06_control_robustness.py` | `results/anomaly_cost_summary.json` | Closed-loop and tariff trials, robustness summary, and `tables/control_robustness.tex`, `electricity_tou.tex`, `dual_rate_identification.tex` in the paper folder |
| `boundary` | `sim_07_transfer_boundary.py` | Pond model and `Supervisor` from the robustness module | 1,530 paired rollouts; `figures/transfer_boundary.pdf` and `.png` |
| `blocks` | `sim_08_block_comparison.py` | Pond model only | 440 rollouts; `tables/block_comparison.tex` in the paper folder |
| `replication` | `sim_09_replication.py` | Original map forecast, frozen from seed `20261019` | 3,600 rollouts; `figures/replication_banks.pdf` in the paper folder |
| `artifacts` | `build_control_artifacts.py` | The four summaries above, plus `figures/transfer_boundary.pdf` | `tables/primary_control.tex`, `primary_supervision.tex`, `transfer_boundary.tex`, `block_design.tex`, `block_comparison_findings.tex`. Copies the transfer figure into the paper folder, then runs the bibliography builder |
| `visuals` | `build_control_visuals.py` | `closed_loop_trials.csv`, `tou_trials.csv`, and `../DataOpen` | Paper figures `closed_loop_veto.pdf`, `control_workflow.pdf`, `energy_hypoxia_frontier.pdf`, `two_compartment_traces.pdf`; tables `structural_stress.tex` and `tou_breakdown.tex`; `results/control_visuals_summary.json` |

`cost` and `anomaly` need the DO summary. `robustness` needs the anomaly summary. `artifacts` needs those results and the transfer-boundary PDF, so run `boundary` before `artifacts` if `figures/transfer_boundary.pdf` is missing. `blocks` and `replication` generate their own rollouts. The master manifest is rewritten only when the literature, DO, network, and TCO summaries all exist.

Primary closed-loop comparisons are `control`, `robustness`, and `boundary`. `blocks` and `replication` are the later sampling checks at a fixed forecast. Literature coverage, the network model, lifecycle cost, and the synthetic alarm benchmark are the remaining modules in the same suite.

## Tests

From the project root:

```powershell
python -m unittest discover -s simulateCode -p "test_*.py"
```

| File | What it checks |
| --- | --- |
| `test_simulations.py` | Residual causality, alarm management, tariff boundaries, veto behaviour, two-bank staging, cost discounting |
| `test_boundary.py` | The saved 1,530-row map is complete, and paired differences follow the trial id |
| `test_block_comparison.py` | Forecasts are crossed with scenario banks; the map-bank diagonal matches the saved 0.70 boundary trials |
| `test_replication.py` | The three new banks are disjoint from the earlier banks; pooled means match `replication_summary.json` |
| `test_observation_sources.py` | The optional FWI pair export matches `../DataOpen/results/open_boundary_summary.json` |

## Design choices that affect interpretation

Module 2 integrates a mass-balance DO model for 30 days at a 5-minute step (`288` steps per day). Policies that share a draw receive the same weather, noise, wide-area-network outages, and cleaning calendar. No controller reads the latent fouling bias. The linear forecast is fit on clean-sensor trajectories. The proposed gate estimates bias from the second half of the pre-dawn aeration window at the nominal transfer coefficient, while the plant coefficient is perturbed, so the estimator is an inexact twin. A raw reading below `3.0 mg/L` forces aeration on. That `3.0 mg/L` floor is the numerical evaluation threshold used in the experiments.

The transfer map uses gains `0.60, 0.65, …, 1.40` (17 values), 30 draws, and policies `local_threshold`, `proposed`, and `veto`. Draw seeds start at `20261021 + 8000`. Intervals are pointwise paired bootstrap intervals from 5,000 resamples.

The block cross freezes three forecast fits (`original50`, `supervision30`, `map30`) and replays them on the original 50-draw bank, the supervision 30-draw bank, and the map 30-draw bank, all at transfer ratio `0.70` with both gain multipliers off. The same ratio can produce different paired effects on different banks. The replication adds bank offsets `12000`, `13000`, and `14000` to seed `20261028`, six predeclared ratios (`0.60, 0.65, 0.70, 0.75, 0.80, 1.00`), and hysteresis versus gate only. Draws are shared across ratios inside a bank. Banks are pooled within a ratio for the reported mean. Ratios are kept separate for inference.

The two-rate identification uses ideal inputs `0.5` and `1.0`. `bank_state_for_capacity` maps those two levels onto one bank or two banks at a fixed speed. Oxygen-transfer capacity is added linearly in the experiment. Protection, contactor logic, and start-up limits are outside this mapping.

Profile I in the cost model is local hysteresis with a 7-day clean. Profile II is the equilibrium gate with a 14-day clean. Profile III adds a communications subscription to the cloud forecast and a 14-day clean. Annual aeration electricity is the mean of the positive-drift and negative-drift 30-day totals, scaled by `365/30`. Monte Carlo draws that never cross inside five years stay censored. Tariff schedules in `config/cost_assumptions.json` are dated Vietnam scenarios (2026 hours from QD963; rates from QD1279/2025), excluding VAT. Eligibility for a three-register production contract is an input, kept as a scenario.

Alarm metrics report precision, event overlap, notification recall, delay, and false-alarm burden together. The anomaly benchmark uses 30 evaluation seeds separate from the development seed. Diagnostic labels are hypotheses about the synthetic fault. They are a screening rule for the numerical study.

Network results keep three calculations separate: an unslotted ALOHA formula for Poisson arrivals, a discrete-event check with heartbeat and event packets on one timeline, and a byte-level ring-buffer replay. FUOTA times are airtime bounds under an EU868 1% duty cycle and under an AS923 400 ms dwell with no 1% cap.

The public 48-pair probe comparison is computed in `DataOpen`, from the pinned local snapshot. `build_control_visuals.py` reuses that generator. Correlation and dispersion lines there describe the repeated pond observations in that snapshot.

Regenerated numerical tables should be checked against the consolidated manuscript before a new result set replaces the tables already embedded in the `.tex` files. Small floating-point differences can appear across BLAS and NumPy builds. The unit tests lock pairing and the archived summaries in this folder.


## IEEE Access Rev1 (10 December 2026)

The revision code is merged into this directory: `run_revision.py`, `match_runtime.py`, `extended_power.py`, `render_figures.py`, and `schedule.py`; see `README_VI.txt`. Physical-board firmware and host tools are in `hardware/`, numerical outputs in `results/`, and numerical/onboard-HIL logs in `logs/`. Kernel serial-conformance logs/results remain in `hardware/logs/` and `hardware/results/`. The revision TOU output is `results/revision_tou_trials.csv`; `results/tou_trials.csv` retains the submitted experiment. They cover the exact 300-draw matched-rate ablation, same-history negative-estimate suppression, zero-bias residual occupancy, common-target persistence, a declared PI comparator, calibration-frozen and retrospectively runtime-matched pre-dawn schedules, switching/TOU/electrical sensitivities, bottom-probe placement and internal plant/membrane refinement. Opt-in scenario keys preserve the submitted simulator defaults. Original `results/` files are retained.

Both MAC-verified physical boards were backed up, erased and flashed with the new onboard ridge/estimator firmware. Four accelerated 72-hour numerical-plant loops per board apply returned MCU commands and retain per-step comparisons. Serial fault/conformance checks are separate. These are not wet-pond, relay or power measurements. Full-flash recovery images are local-only and excluded from public packages. The complete suite has 28 passing tests. No remote publication is performed by these scripts.

Path migration for historical logs/manuscript snapshots is recorded in `MIGRATION_PATHS.json`. Historical command logs retain their exact original text.
