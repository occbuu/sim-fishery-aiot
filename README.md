# Scenario suite for the aquaculture edge-AI manuscript

Bộ mã này sinh Hình 1–5 và các số ở Mục 8 của bản thảo. Đây là thí nghiệm kịch bản có seed, không phải số đo ao thật. Chạy lại từ thư mục này sẽ ghi đè `results/` và `figures/`.

The scripts reproduce the figures and the Section 8 numbers in the full-length manuscript. They are a seeded scenario study. They are not wet-pond measurements, and a score of zero in the literature audit means the examined record did not establish that item.

Tested with Python 3.12, NumPy 2.4, SciPy 1.17, and Matplotlib 3.9.

## Setup

From this directory:

```bash
python -m pip install -r requirements.txt
python run_all_simulations.py
```

Module 2 is the long step. A full run is on the order of 20–25 minutes because each 30-day trajectory is a Python loop at a 5-minute step. Modules 1, 3, and 4 finish in seconds once module 2 has written its JSON. Module 4 stops if `results/do_drift_control_summary.json` is missing, so do not run module 4 before module 2.

Run one module with:

```bash
python sim_01_literature_audit.py
python sim_02_do_drift_control.py
python sim_03_network_buffer_fuota.py
python sim_04_tco_sensitivity.py
```

The master script must be launched from this directory. The modules import each other by bare filename and write next to themselves, using `Path(__file__)`.

## Seed and sample sizes

| Item | Value |
| :--- | :--- |
| Seed | `20261019` |
| Closed-loop draws at 7 and 14 days | 200 paired draws per drift sign |
| Other cleaning cadences on Figure 3(c) | 80 |
| One-factor sweeps | 50, with the extra gain noise turned off |
| Cost draws | 5,000 |
| Step and horizon | 5 min, 30 days |

Policies compared on one draw share the weather, the WAN outages, the noise, the fouling path, and the cleaning calendar. No controller is given the latent bias.

## What each module writes

| Script | Manuscript | Outputs |
| :--- | :--- | :--- |
| `sim_01_literature_audit.py` | Figure 1, Figure 2, Table 2 | `figures/fig1_architecture_readiness.pdf`, `figures/fig2_literature_readiness_audit.pdf`, `results/literature_audit_summary.json`, `results/literature_readiness_matrix.csv` |
| `sim_02_do_drift_control.py` | Figure 3, Table 7, Table 8, Section 8.2 | `figures/fig3_do_drift_control_simulation.pdf`, `results/do_drift_control_summary.json`, `results/do_drift_control_summary.csv` |
| `sim_03_network_buffer_fuota.py` | Figure 4, Section 8.3 | `figures/fig4_network_buffer_fuota.pdf`, `results/network_fuota_summary.json`, `results/network_fuota_summary.csv` |
| `sim_04_tco_sensitivity.py` | Figure 5, Table 9, Section 8.4 | `figures/fig5_tco_monte_carlo_sensitivity.pdf`, `results/tco_monte_carlo_summary.json`, `results/tco_monte_carlo_summary.csv` |
| `run_all_simulations.py` | — | `results/master_simulation_manifest.json` |

Each figure is also saved as a 300 dpi PNG. PDF fonts are embedded as Type 42.

## Design that the numbers depend on

**Dissolved oxygen.** The pond is a well-mixed mass balance. Biofouling adds a bounded bias and a membrane lag. The linear forecast is a ridge model trained on a clean hysteresis trajectory and then frozen. Its features are the current reading, two lags, the hour, and the aeration command. The coefficient on the current reading is greater than one, so a level bias passes into the forecast.

**Equilibrium gate.** After the aerator has already run for 1.25 h before dawn, the bias estimate is the gap between a first-order asymptote and the nominal night equilibrium. The fit uses the second half of that window, from 0.50 h to 1.25 h, at the nominal transfer coefficient `0.52 / h`. It does not invert the membrane lag, and it does not see the plant's perturbed gain.

The absolute residual sets `q`:

- `q = 0`: debiased hysteresis, and the forecast may only turn aeration on earlier.
- `q = 1`: forecast locked out; control stays on the corrected reading.
- `q = 2`: a negative residual is clamped, a positive residual raises the on-threshold by 1.15 mg/L, and the state is a maintenance flag.

A raw reading below 3.0 mg/L forces aeration in every state. The same forced pre-dawn window without this correction is the pulse ablation.

**Network.** The smooth curves are unslotted ALOHA with Poisson arrivals and an independent 1.5% fade loss. The markers are a separate discrete-event count: random phase, one random channel per packet, both packets lost on an overlap. The hybrid marker puts a 15-minute heartbeat and two events per hour on that same timeline. It is not the analytical exponent applied after a heartbeat-only run.

**Buffer.** The replay plays the byte stream, including the front-loaded diagnostic burst. The average-rate fill time is reported beside the replay, not substituted for it.

**FUOTA.** Times are airtime bounds. A 1% duty cycle and an AS923 400 ms dwell with no 1% cap are separate columns. A 10% gateway budget is a design assumption, not a regional rule.

**Cost.** Profile I is local hysteresis cleaned every 7 days. Profile II is the equilibrium gate cleaned every 14 days. Profile III is the cloud forecast on a 14-day clean plus a communications charge. Annual aeration electricity is the average of the positive-drift and negative-drift 30-day totals at that profile's own cleaning interval. The 14-day totals are the `N = 200` block, not a second sample. Visit cost, electricity price, probe life, and an energy-year factor are drawn together for Profiles I and II. Communications and Profile III probe life stay at their anchors, so those rows have no Monte Carlo band.

## Numbers in the indexed results

`results/master_simulation_manifest.json` stores the headline values of the files already in `results/`. After a fresh `python run_all_simulations.py`, the same keys are filled from that run and `runtime_seconds` is no longer null. The manuscript was written from this index:

| Quantity | Value |
| :--- | :--- |
| Positive drift, 14-day clean, gate vs hysteresis | −12.86 h hypoxia, +33.36 kWh |
| Of which the identification pulse accounts for | −3.19 h |
| Gate hypoxia, positive drift | 2.57 h / 30 d |
| Gate hypoxia, negative drift | 0.00 h / 30 d |
| Plant transfer coefficient at 0.70× nominal | gate 22.01 h, hysteresis 17.52 h |
| 7-day hysteresis, positive drift | 3.22 h / 30 d |
| 120-node delivery, Poisson naive / Poisson hybrid / discrete hybrid | 69.47% / 97.52% / 97.63% |
| First critical FIFO loss in the replay | 1.21 d |
| Blended aeration, Profile I / Profile II | 73.73 / 89.23 kWh per 30 d |
| Point-scenario year Profile I exceeds Profile II | 1.00 |
| Monte Carlo median of that year | 0.89 |

Loss weights and unit prices are scenario anchors. Changing them reorders the loss column and the cash flow. It does not change the hypoxia hours or the kilowatt-hours.

## Layout

```text
simulateCode/
  run_all_simulations.py
  sim_01_literature_audit.py
  sim_02_do_drift_control.py
  sim_03_network_buffer_fuota.py
  sim_04_tco_sensitivity.py
  requirements.txt
  results/
  figures/
```

`__pycache__/` is gitignored. No license file is included; add one before a public release.
