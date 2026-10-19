"""
Module 3: LoRaWAN contention, ring-buffer retention, and FUOTA transfer
=======================================================================
Three different calculations are kept separate:

1. Analytical unslotted ALOHA PDR for Poisson arrivals.
2. A discrete-event check with random-phase periodic uplinks. The hybrid
   series places heartbeat and event packets on one timeline. Both packets
   in an overlap are lost. There is no capture effect and no SF orthogonality.
3. A byte-level ring-buffer replay. Retention times are whatever the replay
   produces; Equation 6 is reported beside them, not substituted for them.

FUOTA wall-clock times are airtime bounds under two regional rules:
EU868 1% duty cycle, and AS923 dwell time of 400 ms with no 1% cap.
A 10% gateway airtime budget is reported as a design assumption.
"""

from pathlib import Path
from collections import deque
import json
import csv
import numpy as np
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
    "ytick.labelsize": 8.2,
    "legend.fontsize": 7.6,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

P_FADE = 0.015
N_CHANNELS = 8
RX_CURRENT_A = 0.0105
RX_VOLTAGE_V = 3.3
AS923_DWELL_S = 0.400
EU_DUTY = 0.01
GATEWAY_AIRTIME_BUDGET = 0.10


def lora_time_on_air_s(payload_bytes, sf=9, bw_khz=125, cr=1, preamble_len=8, explicit_header=True, crc=True):
    t_sym_ms = (2 ** sf) / float(bw_khz)
    de = 1 if (sf >= 11 and bw_khz == 125) else 0
    ih = 0 if explicit_header else 1
    crc_bit = 1 if crc else 0
    num = 8 * payload_bytes - 4 * sf + 28 + 16 * crc_bit - 20 * ih
    den = 4 * (sf - 2 * de)
    n_payload = 8 + max(int(np.ceil(num / float(den))) * (cr + 4), 0)
    t_ms = (preamble_len + 4.25) * t_sym_ms + n_payload * t_sym_ms
    return t_ms / 1000.0


def aloha_pdr(n_nodes, packets_per_s, toa_s):
    offered = (n_nodes / N_CHANNELS) * packets_per_s * toa_s
    return (1.0 - P_FADE) * np.exp(-2.0 * offered)


def simulate_periodic_pdr(n_nodes, streams, hours=6.0, seed=1):
    """Random-phase periodic uplinks. streams is a list of (interval_s, toa_s).

    Heartbeats and event packets share one timeline. A packet is lost when its
    airtime overlaps another packet on the same channel. The result is not
    multiplied by an analytical ALOHA factor.
    """
    rng = np.random.default_rng(seed)
    duration = hours * 3600.0
    starts = []
    toas = []
    chans = []
    for interval_s, toa_s in streams:
        for _ in range(int(n_nodes)):
            t = float(rng.uniform(0.0, interval_s))
            while t < duration:
                starts.append(t)
                toas.append(float(toa_s))
                chans.append(int(rng.integers(0, N_CHANNELS)))
                t += interval_s
    if not starts:
        return 1.0
    starts = np.asarray(starts)
    toas = np.asarray(toas)
    chans = np.asarray(chans)
    delivered = 0
    total = 0
    for c in range(N_CHANNELS):
        idx = np.flatnonzero(chans == c)
        order = np.argsort(starts[idx])
        ts = starts[idx][order]
        ta = toas[idx][order]
        total += len(ts)
        if len(ts) == 0:
            continue
        collide = np.zeros(len(ts), dtype=bool)
        if len(ts) > 1:
            overlap = ts[1:] < (ts[:-1] + ta[:-1])
            collide[:-1] |= overlap
            collide[1:] |= overlap
        delivered += int(np.sum(~collide))
    return (delivered / float(total)) * (1.0 - P_FADE)


def _events_for_outage(days):
    """Return a time-ordered list of (t_day, nbytes, is_critical)."""
    events = []
    n_days = int(np.ceil(days))
    for d in range(n_days):
        for h in range(24):
            t0 = d + h / 24.0
            for j in range(4):
                events.append((t0 + (j + 0.5) / (4 * 24.0), 48, True))
            if h < 6:
                for j in range(360):
                    events.append((t0 + (j + 0.5) / (360 * 24.0), 128, False))
            else:
                for j in range(12):
                    events.append((t0 + (j + 0.5) / (12 * 24.0), 64, False))
    events.sort(key=lambda e: e[0])
    return events


def _replay_sized(events, checkpoints, fifo_cap, crit_cap, bulk_cap):
    fifo = deque()
    fifo_bytes = 0
    crit = deque()
    crit_bytes = 0
    bulk = deque()
    bulk_bytes = 0
    critical_recs = []
    first_fifo_loss = [None]
    first_pri_loss = [None]
    survival_fifo = []
    survival_pri = []
    next_check = 0

    def frac(flag):
        if not critical_recs:
            return 100.0
        alive = sum(1 for rec in critical_recs if rec[flag])
        return 100.0 * alive / len(critical_recs)

    for t, nbytes, is_crit in events:
        while next_check < len(checkpoints) and t >= checkpoints[next_check]:
            survival_fifo.append(frac(1))
            survival_pri.append(frac(2))
            next_check += 1
        if is_crit:
            rec = [t, True, True, nbytes, True]
            critical_recs.append(rec)
            fifo.append(rec)
            fifo_bytes += nbytes
            crit.append(rec)
            crit_bytes += nbytes
        else:
            token = [t, False, False, nbytes, False]
            fifo.append(token)
            fifo_bytes += nbytes
            bulk.append(token)
            bulk_bytes += nbytes
        while fifo_bytes > fifo_cap and fifo:
            old = fifo.popleft()
            fifo_bytes -= old[3]
            if old[4] and old[1]:
                old[1] = False
                if first_fifo_loss[0] is None:
                    first_fifo_loss[0] = float(t)
            else:
                old[1] = False
        while crit_bytes > crit_cap and crit:
            old = crit.popleft()
            crit_bytes -= old[3]
            old[2] = False
            if first_pri_loss[0] is None:
                first_pri_loss[0] = float(t)
        while bulk_bytes > bulk_cap and bulk:
            old = bulk.popleft()
            bulk_bytes -= old[3]
    while next_check < len(checkpoints):
        survival_fifo.append(frac(1))
        survival_pri.append(frac(2))
        next_check += 1
    return survival_fifo, survival_pri, first_fifo_loss[0], first_pri_loss[0]


def run_network_buffer_fuota_simulation():
    node_counts = np.array([5, 10, 20, 30, 40, 60, 80, 100, 120])

    toa_naive = lora_time_on_air_s(64, sf=10)
    toa_std = lora_time_on_air_s(36, sf=9)
    toa_hb = lora_time_on_air_s(20, sf=9)
    toa_ev = lora_time_on_air_s(28, sf=9)

    pdr_naive, pdr_std, pdr_prop = [], [], []
    sim_naive, sim_prop = [], []
    for i, n in enumerate(node_counts):
        pdr_naive.append(float(aloha_pdr(n, 1.0 / 60.0, toa_naive) * 100.0))
        pdr_std.append(float(aloha_pdr(n, 1.0 / 300.0, toa_std) * 100.0))
        # Hybrid: heartbeat every 15 min plus 2 events per hour.
        p_hb = aloha_pdr(n, 1.0 / 900.0, toa_hb)
        # Approximate the added event load on the same ALOHA exponent.
        g_extra = (n / N_CHANNELS) * (2.0 / 3600.0) * toa_ev
        pdr_prop.append(float(p_hb * np.exp(-2.0 * g_extra) * 100.0))
        sim_naive.append(float(np.mean([
            simulate_periodic_pdr(n, [(60.0, toa_naive)], hours=12.0, seed=1000 + 20 * i + s) for s in range(6)
        ]) * 100.0))
        sim_prop.append(float(np.mean([
            simulate_periodic_pdr(
                n, [(900.0, toa_hb), (1800.0, toa_ev)], hours=24.0, seed=2000 + 20 * i + s,
            )
            for s in range(6)
        ]) * 100.0))

    checkpoints = np.round(np.linspace(0.5, 14.0, 28), 4)
    survival_fifo, survival_pri, fifo_loss_day, pri_loss_day = _replay_sized(
        _events_for_outage(14.0), checkpoints, 512 * 1024, int(0.20 * 512 * 1024), int(0.80 * 512 * 1024),
    )
    # Byte budgets used by Equation 6, matched to the event generator.
    crit_bytes_day = 24 * 4 * 48
    routine_bytes_day = 18 * 12 * 64
    burst_bytes_day = 6 * 360 * 128
    all_bytes_day = crit_bytes_day + routine_bytes_day + burst_bytes_day
    analytical_fifo_days = (512 * 1024) / all_bytes_day
    analytical_pri_days = (0.20 * 512 * 1024) / crit_bytes_day

    model_tiers = [
        ("FP32 full (180 KB)", 180 * 1024),
        ("FP16 pruned (48 KB)", 48 * 1024),
        ("INT8 TinyML (12 KB)", 12 * 1024),
        ("Linear delta (1.5 KB)", int(1.5 * 1024)),
    ]
    frag_payload = 48
    toa_frag = lora_time_on_air_s(frag_payload + 8, sf=9)
    dwell_ok = toa_frag <= AS923_DWELL_S + 1e-9
    redundancy = 1.25
    rx_w = RX_CURRENT_A * RX_VOLTAGE_V

    fuota_rows = []
    for label, size_b in model_tiers:
        n_frags = int(np.ceil((size_b / float(frag_payload)) * redundancy))
        air_s = n_frags * toa_frag
        row = {
            "tier": label,
            "size_kb": round(size_b / 1024.0, 1),
            "fragments": n_frags,
            "toa_fragment_s": round(toa_frag, 4),
            "fragment_fits_as923_400ms": bool(dwell_ok),
            "active_airtime_h": round(air_s / 3600.0, 4),
            "eu868_1pct_hours": round((air_s / EU_DUTY) / 3600.0, 2),
            "as923_back_to_back_hours": round(air_s / 3600.0, 3) if dwell_ok else None,
            "as923_10pct_gateway_budget_hours": round((air_s / GATEWAY_AIRTIME_BUDGET) / 3600.0, 2) if dwell_ok else None,
            "node_rx_energy_j": round(air_s * rx_w, 2),
        }
        fuota_rows.append(row)

    with open(RESULTS_DIR / "network_fuota_summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fuota_rows[0].keys()))
        writer.writeheader()
        writer.writerows(fuota_rows)

    net_summary = {
        "lorawan_scaling": {
            "node_counts": node_counts.tolist(),
            "pdr_analytical_poisson_naive_60s_64B_sf10": [round(x, 2) for x in pdr_naive],
            "pdr_analytical_poisson_periodic_300s_36B_sf9": [round(x, 2) for x in pdr_std],
            "pdr_analytical_poisson_hybrid_sf9": [round(x, 2) for x in pdr_prop],
            "pdr_discrete_event_periodic_naive": [round(x, 2) for x in sim_naive],
            "pdr_discrete_event_periodic_hybrid": [round(x, 2) for x in sim_prop],
            "note": "Analytical curves are unslotted ALOHA with Poisson arrivals and an independent 1.5% fade loss. Discrete-event points use random-phase periodic transmissions and lose both packets on overlap.",
        },
        "buffer_retention": {
            "fifo_first_loss_day": None if fifo_loss_day is None else round(float(fifo_loss_day), 2),
            "priority_first_loss_day": None if pri_loss_day is None else round(float(pri_loss_day), 2),
            "analytical_fifo_days_all_streams": round(float(analytical_fifo_days), 2),
            "analytical_priority_days": round(float(analytical_pri_days), 2),
            "crit_bytes_per_day": crit_bytes_day,
            "routine_bytes_per_day": routine_bytes_day,
            "burst_bytes_per_day": burst_bytes_day,
        },
        "fuota_tiers": fuota_rows,
        "rx_assumption": "10.5 mA at 3.3 V during fragment airtime, no extra wake overhead",
    }
    (RESULTS_DIR / "network_fuota_summary.json").write_text(json.dumps(net_summary, indent=2), encoding="utf-8")
    _plot(node_counts, pdr_naive, pdr_std, pdr_prop, sim_naive, sim_prop, checkpoints, survival_fifo, survival_pri, fuota_rows, net_summary)
    print("[Module 3] Network, buffer, and FUOTA calculations completed.")
    return net_summary


def _plot(node_counts, pdr_naive, pdr_std, pdr_prop, sim_naive, sim_prop, checkpoints, survival_fifo, survival_pri, fuota_rows, net_summary):
    fig = plt.figure(figsize=(12.4, 4.05))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.0, 1.15], wspace=0.38)

    ax0 = fig.add_subplot(gs[0, 0])
    ax0.plot(node_counts, pdr_naive, "-", color="#E63946", lw=1.5, label="Poisson, 64 B / 1 min")
    ax0.plot(node_counts, sim_naive, "^", color="#E63946", ms=5, label="Periodic check, 64 B / 1 min")
    ax0.plot(node_counts, pdr_std, "-", color="#457B9D", lw=1.5, label="Poisson, 36 B / 5 min")
    ax0.plot(node_counts, pdr_prop, "-", color="#2A9D8F", lw=1.7, label="Poisson, heartbeat + event")
    ax0.plot(node_counts, sim_prop, "o", color="#2A9D8F", ms=4.5, label="Periodic check, hybrid")
    ax0.axhline(90.0, color="#666666", ls=":", lw=1.0)
    ax0.set_xlabel("Nodes")
    ax0.set_ylabel("Packet delivery ratio (%)")
    ax0.set_title("(a) LoRaWAN delivery", fontweight="bold")
    ax0.set_ylim(20, 104)
    ax0.grid(True, ls="--", alpha=0.4)
    ax0.legend(loc="lower left", fontsize=6.6, frameon=True)

    ax1 = fig.add_subplot(gs[0, 1])
    ax1.plot(checkpoints, survival_fifo, "--", color="#E76F51", lw=1.7, label="Single FIFO replay")
    ax1.plot(checkpoints, survival_pri, "-", color="#1D3557", lw=1.8, label="20% priority partition")
    fifo_day = net_summary["buffer_retention"]["fifo_first_loss_day"]
    pri_day = net_summary["buffer_retention"]["priority_first_loss_day"]
    if fifo_day is not None:
        ax1.axvline(fifo_day, color="#E76F51", ls=":", lw=1.1)
    ax1.set_xlabel("Outage duration (days)")
    ax1.set_ylabel("Critical records still stored (%)")
    ax1.set_title("(b) Ring-buffer replay", fontweight="bold")
    ax1.set_ylim(0, 108)
    ax1.grid(True, ls="--", alpha=0.4)
    ax1.legend(loc="lower left", fontsize=7.2, frameon=True)
    note = f"FIFO loses a critical record at {fifo_day} d" if fifo_day else "FIFO retained all critical records"
    if pri_day is None:
        note += "\nPriority partition retained 100% to 14 d"
    ax1.text(
        0.97, 0.78, note, transform=ax1.transAxes, ha="right", va="top", fontsize=6.8,
        color="#1D3557", linespacing=1.15,
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": "#DDDDDD", "alpha": 0.92},
    )

    ax2 = fig.add_subplot(gs[0, 2])
    labels = ["FP32\n180 KB", "FP16\n48 KB", "INT8\n12 KB", "Linear\n1.5 KB"]
    eu = [r["eu868_1pct_hours"] for r in fuota_rows]
    asia = [r["as923_back_to_back_hours"] for r in fuota_rows]
    y = np.arange(len(labels))
    ax2.barh(y + 0.16, eu, height=0.32, color="#E63946", edgecolor="#1D3557", label="EU868, 1% duty cycle")
    ax2.barh(y - 0.16, asia, height=0.32, color="#1D3557", edgecolor="#1D3557", label="AS923, dwell only")
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=7.6)
    ax2.invert_yaxis()
    ax2.set_xscale("log")
    ax2.set_xlabel("Transfer time (hours, log scale)")
    ax2.set_title("(c) FUOTA regional bound", fontweight="bold")
    ax2.grid(axis="x", ls="--", alpha=0.4)
    ax2.legend(fontsize=6.8, loc="lower right")
    ax2.set_xlim(0.002, 400)

    fig.savefig(FIG_DIR / "fig4_network_buffer_fuota.pdf")
    fig.savefig(FIG_DIR / "fig4_network_buffer_fuota.png")
    plt.close(fig)


if __name__ == "__main__":
    run_network_buffer_fuota_simulation()
