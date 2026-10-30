"""Run the V3 experiments in dependency order and index their outputs.

Paths are resolved from this file; any working directory is supported.
Use --list to inspect modules or --only to select experiments.
"""

from pathlib import Path
import json
import time
import argparse
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
SUITE_VERSION = "V3"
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
    modules = {
        'audit': ('sim_01_literature_audit.py', 'Literature evidence and architecture'),
        'control': ('sim_02_do_drift_control.py', 'DO dynamics and aeration control'),
        'network': ('sim_03_network_buffer_fuota.py', 'LoRaWAN, buffering and FUOTA'),
        'cost': ('sim_04_tco_sensitivity.py', 'Lifecycle cost and sensitivity'),
        'anomaly': ('sim_05_anomaly_cost.py', 'Anomaly detection and Vietnam costs'),
        'robustness': ('sim_06_control_robustness.py', 'Control stress, identification and electricity'),
        'boundary': ('sim_07_transfer_boundary.py', 'Independent paired transfer-response map'),
        'blocks': ('sim_08_block_comparison.py', 'Cross forecast seeds and scenario banks at ratio 0.70'),
        'replication': ('sim_09_replication.py', 'Three new 100-draw transfer-response banks'),
        'artifacts': ('build_control_artifacts.py', 'Primary control tables and transfer figure'),
        'visuals': ('build_control_visuals.py', 'Matched policy figures and supplementary structural/TOU evidence'),
    }
    parser = argparse.ArgumentParser(description='V3 aquaculture simulation suite')
    parser.add_argument('--list', action='store_true', help='Show available experiments without running them')
    parser.add_argument('--only', nargs='+', choices=modules, help='Run selected experiments in dependency order')
    args = parser.parse_args()
    if args.list:
        for name, (script, description) in modules.items():
            print(f'{name:12} {script:36} {description}')
        return
    t0 = time.time()
    print("=" * 72)
    print("RUNNING AQUACULTURE EDGE AI DEPLOYMENT READINESS SIMULATION SUITE")
    print("=" * 72)

    selected = set(args.only or modules)
    for name, (script, _) in modules.items():
        if name in selected:
            print(f'Running {name}: {script}', flush=True)
            subprocess.run([sys.executable, str(ROOT / script)], cwd=ROOT, check=True)

    paths = ['literature_audit_summary.json', 'do_drift_control_summary.json',
             'network_fuota_summary.json', 'tco_monte_carlo_summary.json']
    if not all((RESULTS_DIR / path).exists() for path in paths):
        print('Selected experiments completed. Run the full suite to create the master manifest.')
        return
    lit_summary, do_summary, net_summary, tco_summary = [
        json.loads((RESULTS_DIR / path).read_text(encoding='utf-8')) for path in paths
    ]

    master_manifest = build_manifest(
        lit_summary, do_summary, net_summary, tco_summary, round(time.time() - t0, 2),
    )
    master_manifest['executed_modules'] = [name for name in modules if name in selected]
    master_manifest['execution_scope'] = 'full' if len(selected) == len(modules) else 'partial; other outputs reused'
    master_manifest['files'].update(anomaly_cost='results/anomaly_cost_summary.json',
                                    robustness='results/control_robustness_summary.json',
                                    transfer_boundary='results/transfer_boundary_summary.json',
                                    block_comparison='results/block_comparison_summary.json',
                                    replication='results/replication_summary.json')
    manifest_path = write_manifest(master_manifest)
    print("=" * 72)
    print(f"SELECTED SIMULATIONS COMPLETED IN {master_manifest['runtime_seconds']} s")
    print(f"Manifest written to: {manifest_path}")
    print("=" * 72)


if __name__ == "__main__":
    main()
