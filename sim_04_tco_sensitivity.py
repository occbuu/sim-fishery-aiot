"""
Module 4: Five-year TCO with the aeration energy taken from Module 2
====================================================================
Profile I is paired with local hysteresis and a 7-day clean.
Profile II is paired with the equilibrium gate and a 14-day clean.
Profile III is paired with the cloud linear forecast, a 14-day clean,
and a recurring communications subscription.

Annual aeration electricity is the average of the positive-drift and
negative-drift 30-day totals at that cleaning interval, scaled by 365/30.
It is a scenario bridge between the mechanistic runs and the cash-flow
model. It is not a utility bill.

The Monte Carlo draws prices, lives, and a shared energy-year factor for
Profiles I and II together, then records the year at which Profile I's
cumulative discounted cost exceeds Profile II. Draws with no crossing
inside five years are kept as censored, not forced across.
"""

from pathlib import Path
import json
import csv
import numpy as np
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9.5,
    "axes.labelsize": 10,
    "axes.titlesize": 9.8,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.1,
    "legend.fontsize": 7.6,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

HORIZON = 5
DAYS_PER_YEAR = 365.0
SIM_DAYS = 30.0


def _blend_kwh(block, policy):
    pos = block["positive"][policy]["energy_kwh_mean"]
    neg = block["negative_energy"][policy]
    return 0.5 * (pos + neg)


def _hypoxia(block, policy):
    return block["positive"][policy]["hypoxia_hours_mean"]


def load_control_link():
    path = RESULTS_DIR / "do_drift_control_summary.json"
    if not path.exists():
        raise FileNotFoundError("Run sim_02 before sim_04 so TCO can read aeration energy.")
    data = json.loads(path.read_text(encoding="utf-8"))
    sweep = data["cleaning_sweep"]
    return {
        "I": {
            "policy": "local_threshold",
            "clean_days": 7,
            "kwh_30d": _blend_kwh(sweep["7"], "local_threshold"),
            "hypoxia_h_30d_positive": _hypoxia(sweep["7"], "local_threshold"),
        },
        "II": {
            "policy": "proposed",
            "clean_days": 14,
            "kwh_30d": _blend_kwh(sweep["14"], "proposed"),
            "hypoxia_h_30d_positive": _hypoxia(sweep["14"], "proposed"),
        },
        "III": {
            "policy": "cloud_ar",
            "clean_days": 14,
            "kwh_30d": _blend_kwh(sweep["14"], "cloud_ar"),
            "hypoxia_h_30d_positive": _hypoxia(sweep["14"], "cloud_ar"),
        },
    }


def annual_operating(profile, kwh_30d, visit_usd, elec_usd):
    visits = DAYS_PER_YEAR / profile["clean_days"]
    maint = visits * visit_usd
    repl = profile["probe_unit"] / profile["probe_life"]
    energy = kwh_30d * (DAYS_PER_YEAR / SIM_DAYS) * elec_usd
    comm = profile["comm"]
    return maint + repl + energy + comm, {
        "maintenance": maint, "replacement": repl, "aeration_electricity": energy, "communications": comm,
    }


def trajectory(node, gw, n_ponds, annual, discount, horizon=HORIZON):
    c0 = node + gw / float(n_ponds)
    out = [c0]
    cum = c0
    for t in range(1, horizon + 1):
        cum += annual / ((1.0 + discount) ** t)
        out.append(cum)
    return np.asarray(out, dtype=float)


def crossover_year(low_capex, high_capex):
    """First time the initially cheaper curve exceeds the other. None if it never does."""
    if low_capex[0] > high_capex[0]:
        return 0.0
    for t in range(1, len(low_capex)):
        before = low_capex[t - 1] - high_capex[t - 1]
        after = low_capex[t] - high_capex[t]
        if before <= 0.0 and after > 0.0:
            frac = abs(before) / (abs(before) + abs(after))
            return float(t - 1) + frac
    return None


def run_tco_simulation():
    link = load_control_link()
    rng = np.random.default_rng(20261019)
    n_mc = 5000
    n_ponds0 = 6
    discount0 = 0.06
    elec0 = 0.12
    visit0 = 15.0

    profiles = {
        "I": dict(node=210.0, gw=240.0, probe_unit=160.0, probe_life=0.60, clean_days=7.0, comm=35.0),
        "II": dict(node=640.0, gw=660.0, probe_unit=290.0, probe_life=2.50, clean_days=14.0, comm=25.0),
        "III": dict(node=2150.0, gw=1200.0, probe_unit=320.0, probe_life=3.00, clean_days=14.0, comm=240.0),
    }
    years = np.arange(0, HORIZON + 1)
    traj = {}
    breakdown = {}
    for key, prof in profiles.items():
        annual, parts = annual_operating(prof, link[key]["kwh_30d"], visit0, elec0)
        traj[key] = trajectory(prof["node"], prof["gw"], n_ponds0, annual, discount0)
        breakdown[key] = {k: round(float(v), 1) for k, v in parts.items()}
        breakdown[key]["annual_operating"] = round(float(annual), 1)
        breakdown[key]["year0"] = round(float(traj[key][0]), 1)
        breakdown[key]["year5"] = round(float(traj[key][-1]), 1)

    cross0 = crossover_year(traj["I"], traj["II"])

    pond_grid = np.arange(1, 21)
    scale = {k: [] for k in profiles}
    for n_ponds in pond_grid:
        # Travel does not fall linearly; a weak sharing of the visit is applied.
        visit_scale = 0.70 + 0.30 * np.sqrt(6.0 / float(n_ponds))
        for key, prof in profiles.items():
            annual, _ = annual_operating(prof, link[key]["kwh_30d"], visit0 * visit_scale, elec0)
            scale[key].append(float(trajectory(prof["node"], prof["gw"], n_ponds, annual, discount0)[-1]))

    # Paired Monte Carlo. Shared market factors, profile-specific hardware.
    mc_discount = rng.uniform(0.03, 0.10, n_mc)
    mc_ponds = rng.integers(2, 16, n_mc).astype(float)
    mc_visit = rng.uniform(8.0, 28.0, n_mc)
    mc_elec = rng.uniform(0.08, 0.18, n_mc)
    mc_kwh_scale = rng.uniform(0.70, 1.40, n_mc)
    mc_node_i = rng.uniform(140.0, 280.0, n_mc)
    mc_node_ii = rng.uniform(480.0, 820.0, n_mc)
    mc_life_i = rng.uniform(0.35, 0.90, n_mc)
    mc_life_ii = rng.uniform(1.20, 3.80, n_mc)

    tco_i = np.zeros(n_mc)
    tco_ii = np.zeros(n_mc)
    cross = np.full(n_mc, np.nan)
    part_names = ("maintenance", "replacement", "aeration_electricity", "communications")
    parts_mc = {p: {name: np.zeros(n_mc) for name in part_names} for p in ("I", "II", "III")}
    for i in range(n_mc):
        prof_i = dict(profiles["I"])
        prof_ii = dict(profiles["II"])
        prof_i["probe_life"] = float(mc_life_i[i])
        prof_ii["probe_life"] = float(mc_life_ii[i])
        ann_i, parts_i = annual_operating(prof_i, link["I"]["kwh_30d"] * mc_kwh_scale[i], mc_visit[i], mc_elec[i])
        ann_ii, parts_ii = annual_operating(prof_ii, link["II"]["kwh_30d"] * mc_kwh_scale[i], mc_visit[i], mc_elec[i])
        # Profile III keeps its stated probe life. Visit price, electricity price,
        # and the energy-year factor are the shared market draws.
        _, parts_iii = annual_operating(
            profiles["III"], link["III"]["kwh_30d"] * mc_kwh_scale[i], mc_visit[i], mc_elec[i],
        )
        for name in part_names:
            parts_mc["I"][name][i] = parts_i[name]
            parts_mc["II"][name][i] = parts_ii[name]
            parts_mc["III"][name][i] = parts_iii[name]
        tr_i = trajectory(mc_node_i[i], profiles["I"]["gw"], mc_ponds[i], ann_i, mc_discount[i])
        tr_ii = trajectory(mc_node_ii[i], profiles["II"]["gw"], mc_ponds[i], ann_ii, mc_discount[i])
        tco_i[i] = tr_i[-1]
        tco_ii[i] = tr_ii[-1]
        c_year = crossover_year(tr_i, tr_ii)
        if c_year is not None:
            cross[i] = c_year

    crossed = np.isfinite(cross)
    n_cross = int(np.sum(crossed))
    cross_vals = cross[crossed]

    # One-at-a-time swings for Profile II, other inputs at the point scenario.
    oat_specs = [
        ("Visit cost (USD)", "visit", 8.0, 28.0),
        ("Electricity (USD/kWh)", "elec", 0.08, 0.18),
        ("Probe life II (yr)", "life", 1.2, 3.8),
        ("Node BOM II (USD)", "node", 480.0, 820.0),
        ("Ponds sharing gateway", "ponds", 2, 15),
        ("Discount rate", "discount", 0.03, 0.10),
        ("Energy-year factor", "kwh", 0.70, 1.40),
    ]

    def tco_ii_at(visit, elec, life, node, ponds, discount, kwh):
        prof = dict(profiles["II"])
        prof["probe_life"] = life
        annual, _ = annual_operating(prof, link["II"]["kwh_30d"] * kwh, visit, elec)
        return float(trajectory(node, prof["gw"], ponds, annual, discount)[-1])

    base_inputs = dict(visit=visit0, elec=elec0, life=profiles["II"]["probe_life"], node=profiles["II"]["node"],
                       ponds=n_ponds0, discount=discount0, kwh=1.0)
    oat_rows = []
    for name, key, lo, hi in oat_specs:
        low_in = dict(base_inputs)
        high_in = dict(base_inputs)
        low_in[key] = lo
        high_in[key] = hi
        t_lo = tco_ii_at(**low_in)
        t_hi = tco_ii_at(**high_in)
        oat_rows.append({
            "parameter": name,
            "tco_at_low_usd": round(t_lo, 1),
            "tco_at_high_usd": round(t_hi, 1),
            "swing_usd": round(abs(t_hi - t_lo), 1),
        })

    # Spearman against Profile II TCO in the joint sample. Probe life and node are profile-specific.
    spearman_inputs = [
        ("Visit cost", mc_visit),
        ("Electricity price", mc_elec),
        ("Probe life II", mc_life_ii),
        ("Node BOM II", mc_node_ii),
        ("Ponds", mc_ponds),
        ("Discount rate", mc_discount),
        ("Energy-year factor", mc_kwh_scale),
    ]
    spearman_rows = []
    for name, arr in spearman_inputs:
        rho, pval = spearmanr(arr, tco_ii)
        spearman_rows.append({
            "parameter": name, "spearman_rho": round(float(rho), 3), "p_value": float(pval),
        })
    spearman_rows.sort(key=lambda r: abs(r["spearman_rho"]), reverse=True)

    def qstats(arr):
        return {
            "mean": round(float(np.mean(arr)), 2),
            "p10": round(float(np.percentile(arr, 10)), 2),
            "p50": round(float(np.percentile(arr, 50)), 2),
            "p90": round(float(np.percentile(arr, 90)), 2),
        }

    summary = {
        "point_scenario": {
            "n_ponds": n_ponds0,
            "discount_rate": discount0,
            "electricity_usd_per_kwh": elec0,
            "visit_usd": visit0,
            "profiles": profiles,
            "control_link": link,
            "annual_breakdown_usd": breakdown,
            "trajectories": {k: [round(float(v), 1) for v in traj[k]] for k in traj},
            "years": years.tolist(),
            "crossover_year_I_exceeds_II": None if cross0 is None else round(float(cross0), 2),
        },
        "monte_carlo": {
            "draws": n_mc,
            "fraction_I_exceeds_II_within_5y": round(n_cross / n_mc, 3),
            "crossover_year_when_it_occurs": None if n_cross == 0 else qstats(cross_vals),
            "tco5_profile_I": qstats(tco_i),
            "tco5_profile_II": qstats(tco_ii),
            "fraction_I_cheaper_at_year5": round(float(np.mean(tco_i < tco_ii)), 3),
            "annual_components_usd": {
                prof: {name: qstats(parts_mc[prof][name]) for name in part_names} for prof in ("I", "II", "III")
            },
        },
        "spearman_profile_II": spearman_rows,
        "oat_profile_II": oat_rows,
        "scale_n_ponds": {
            "n": pond_grid.tolist(),
            "I": [round(v, 1) for v in scale["I"]],
            "II": [round(v, 1) for v in scale["II"]],
            "III": [round(v, 1) for v in scale["III"]],
        },
    }
    (RESULTS_DIR / "tco_monte_carlo_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with open(RESULTS_DIR / "tco_monte_carlo_summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(spearman_rows[0].keys()))
        writer.writeheader()
        writer.writerows(spearman_rows)

    _plot(years, traj, pond_grid, scale, cross, cross0)
    print("[Module 4] TCO Monte Carlo completed.")
    return summary


def _plot(years, traj, pond_grid, scale, cross, cross0):
    fig = plt.figure(figsize=(12.4, 3.95))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.05], wspace=0.38)

    ax0 = fig.add_subplot(gs[0, 0])
    ax0.plot(years, traj["I"], "--^", color="#E63946", lw=1.6, label="I: hysteresis, 7-day clean")
    ax0.plot(years, traj["II"], "-o", color="#2A9D8F", lw=1.8, label="II: gated, 14-day clean")
    ax0.plot(years, traj["III"], "-.s", color="#457B9D", lw=1.5, label="III: cloud forecast")
    if cross0 is not None:
        ax0.axvline(cross0, color="#9B1B26", ls=":", lw=1.1)
        y_cross = float(np.interp(cross0, years, traj["II"]))
        # Sit in the gap between Profile I and Profile III, clear of the year-1 markers.
        ax0.annotate(
            f"Cross {cross0:.2f} yr",
            xy=(cross0, y_cross),
            xytext=(2.85, 620),
            arrowprops={"arrowstyle": "->", "color": "#9B1B26", "lw": 0.8},
            fontsize=7.2, color="#9B1B26", fontweight="bold", ha="left", va="bottom",
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "none", "alpha": 0.95},
            zorder=6,
        )
    ax0.set_xlabel("Year")
    ax0.set_ylabel("Cumulative discounted USD / pond")
    ax0.set_title("(a) Point-scenario TCO", fontweight="bold")
    ax0.grid(True, ls="--", alpha=0.4)
    ax0.legend(fontsize=6.9, loc="upper left")

    ax1 = fig.add_subplot(gs[0, 1])
    ax1.plot(pond_grid, scale["I"], "--", color="#E63946", lw=1.6, label="Profile I")
    ax1.plot(pond_grid, scale["II"], "-", color="#2A9D8F", lw=1.8, label="Profile II")
    ax1.plot(pond_grid, scale["III"], "-.", color="#457B9D", lw=1.5, label="Profile III")
    ax1.set_xlabel("Ponds sharing the gateway")
    ax1.set_ylabel("5-year TCO per pond (USD)")
    ax1.set_title("(b) Shared-gateway scale", fontweight="bold")
    ax1.grid(True, ls="--", alpha=0.4)
    ax1.legend(fontsize=7.2)

    ax2 = fig.add_subplot(gs[0, 2])
    finite = cross[np.isfinite(cross)]
    censored = int(np.sum(~np.isfinite(cross)))
    if len(finite):
        ax2.hist(finite, bins=np.linspace(0, 5, 16), color="#1D3557", edgecolor="white")
    ax2.set_xlim(0, 5)
    ax2.set_xlabel("Year Profile I exceeds Profile II")
    ax2.set_ylabel("Monte Carlo draws")
    ax2.set_title("(c) Crossover distribution", fontweight="bold")
    ax2.text(
        0.98, 0.95, f"No crossover within 5 yr: {censored} / {len(cross)} draws",
        transform=ax2.transAxes, fontsize=7.2, va="top", ha="right", color="#333333",
    )
    ax2.grid(axis="y", ls="--", alpha=0.4)

    fig.savefig(FIG_DIR / "fig5_tco_monte_carlo_sensitivity.pdf")
    fig.savefig(FIG_DIR / "fig5_tco_monte_carlo_sensitivity.png")
    plt.close(fig)


if __name__ == "__main__":
    run_tco_simulation()
