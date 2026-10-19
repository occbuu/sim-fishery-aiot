"""
Run the four scenario modules and write results/master_simulation_manifest.json.

  1. sim_01_literature_audit.py       -> Fig 1, Fig 2, literature_readiness_matrix.csv
  2. sim_02_do_drift_control.py       -> Fig 3, do_drift_control_summary.csv/.json
  3. sim_03_network_buffer_fuota.py   -> Fig 4, network_fuota_summary.csv/.json
  4. sim_04_tco_sensitivity.py        -> Fig 5, tco_monte_carlo_summary.csv/.json

Run this file from the simulateCode directory. Module 4 reads the JSON
written by module 2, so the modules must stay in this order.
"""

from pathlib import Path
import json
import time
from sim_01_literature_audit import run_literature_audit
from sim_02_do_drift_control import run_do_drift_simulation
from sim_03_network_buffer_fuota import run_network_buffer_fuota_simulation
from sim_04_tco_sensitivity import run_tco_simulation

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
SUITE_VERSION = "full-length-v5"
SEED = 20261019


def _round(value, digits=2):
    if value is None:
        return None
    return round(float(value), digits)


def build_manifest(lit_summary, do_summary, net_summary, tco_summary, runtime_seconds):
    """Index the module files and the numbers cited in the manuscript."""
    pos = do_summary["positive"]["policies"]
    neg = do_summary["negative"]["policies"]
    paired = do_summary["positive"]["paired_minus_hysteresis"]["proposed"]
    paired_neg = do_summary["negative"]["paired_minus_hysteresis"]["proposed"]
    sweep = do_summary["cleaning_sweep"]
    counts = net_summary["lorawan_scaling"]["node_counts"]
    i120 = counts.index(120)
    link = tco_summary["point_scenario"]["control_link"]
    annual = tco_summary["monte_carlo"]["annual_components_usd"]
    cross = tco_summary["monte_carlo"]["crossover_year_when_it_occurs"]
    return {
        "suite_version": SUITE_VERSION,
        "execution_seed": SEED,
        "runtime_seconds": runtime_seconds,
        "runtime_note": (
            None if runtime_seconds is not None else
            "Indexed from the result files already in results/. A fresh run of run_all_simulations.py replaces this with a measured runtime."
        ),
        "epistemological_note": (
            "Outputs are reproducible scenario calculations: a mechanistic closed-loop "
            "pond model with paired controllers, an ALOHA formula checked by a periodic "
            "discrete-event model of heartbeat and event packets on one timeline, a "
            "byte-level ring-buffer replay, FUOTA airtime bounds, and a Monte Carlo "
            "cash-flow model linked to the simulated aeration energy. None of these "
            "outputs are wet-pond measurements."
        ),
        "files": {
            "literature_audit": "results/literature_audit_summary.json",
            "literature_matrix": "results/literature_readiness_matrix.csv",
            "do_drift_control": "results/do_drift_control_summary.json",
            "network_buffer_fuota": "results/network_fuota_summary.json",
            "tco_monte_carlo": "results/tco_monte_carlo_summary.json",
            "figures": "figures/fig1_architecture_readiness.pdf through fig5_tco_monte_carlo_sensitivity.pdf",
        },
        "literature_audit_anchors": lit_summary.get("study_count"),
        "headline": {
            "positive_14d_n": sweep["14"]["n"],
            "proposed_positive_hypoxia_h": _round(pos["proposed"]["hypoxia_hours_mean"]),
            "hysteresis_positive_hypoxia_h": _round(pos["local_threshold"]["hypoxia_hours_mean"]),
            "proposed_minus_hysteresis_hypoxia_h": _round(paired["hypoxia_hours"]["mean"]),
            "proposed_minus_hysteresis_energy_kwh": _round(paired["energy_kwh"]["mean"]),
            "pulse_minus_hysteresis_hypoxia_h": _round(
                do_summary["positive"]["paired_minus_hysteresis"]["ident_pulse"]["hypoxia_hours"]["mean"]
            ),
            "proposed_negative_hypoxia_h": _round(neg["proposed"]["hypoxia_hours_mean"]),
            "proposed_minus_hysteresis_false_aer_h": _round(paired_neg["false_aer_hours"]["mean"]),
            "proposed_minus_hysteresis_negative_energy_kwh": _round(paired_neg["energy_kwh"]["mean"]),
            "k_aer_0p70_proposed_hypoxia_h": do_summary["sensitivity_hypoxia_h"]["k_aer_scale"]["0.7"]["proposed"],
            "k_aer_0p70_hysteresis_hypoxia_h": do_summary["sensitivity_hypoxia_h"]["k_aer_scale"]["0.7"]["local_threshold"],
            "clean7_hysteresis_hypoxia_h": _round(sweep["7"]["positive"]["local_threshold"]["hypoxia_hours_mean"]),
            "pdr_120_poisson_naive_pct": counts and net_summary["lorawan_scaling"]["pdr_analytical_poisson_naive_60s_64B_sf10"][i120],
            "pdr_120_poisson_hybrid_pct": net_summary["lorawan_scaling"]["pdr_analytical_poisson_hybrid_sf9"][i120],
            "pdr_120_discrete_hybrid_pct": net_summary["lorawan_scaling"]["pdr_discrete_event_periodic_hybrid"][i120],
            "fifo_first_critical_loss_day": net_summary["buffer_retention"]["fifo_first_loss_day"],
            "profile_I_kwh_30d": _round(link["I"]["kwh_30d"]),
            "profile_II_kwh_30d": _round(link["II"]["kwh_30d"]),
            "profile_II_positive_hypoxia_h": _round(link["II"]["hypoxia_h_30d_positive"]),
            "crossover_year_point": tco_summary["point_scenario"]["crossover_year_I_exceeds_II"],
            "crossover_year_mc_p50": cross["p50"] if cross else None,
            "maintenance_I_p10_p90": [_round(annual["I"]["maintenance"]["p10"], 1), _round(annual["I"]["maintenance"]["p90"], 1)],
            "maintenance_II_p10_p90": [_round(annual["II"]["maintenance"]["p10"], 1), _round(annual["II"]["maintenance"]["p90"], 1)],
        },
    }


def write_manifest(manifest):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / "master_simulation_manifest.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path


def main():
    t0 = time.time()
    print("=" * 72)
    print("RUNNING AQUACULTURE EDGE AI DEPLOYMENT READINESS SIMULATION SUITE")
    print("=" * 72)

    lit_summary = run_literature_audit()
    do_summary, _clean_sweep = run_do_drift_simulation()
    net_summary = run_network_buffer_fuota_simulation()
    tco_summary = run_tco_simulation()

    master_manifest = build_manifest(
        lit_summary, do_summary, net_summary, tco_summary, round(time.time() - t0, 2),
    )
    manifest_path = write_manifest(master_manifest)
    print("=" * 72)
    print(f"ALL SIMULATIONS COMPLETED IN {master_manifest['runtime_seconds']} s")
    print(f"Manifest written to: {manifest_path}")
    print("=" * 72)


if __name__ == "__main__":
    main()
