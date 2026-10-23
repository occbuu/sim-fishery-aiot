"""
Module 1: Literature Evidence Readiness Audit & Architecture Schematics
======================================================================
Quantifies the evidence coverage of purposively selected primary aquaculture
AIoT studies across the six Deployment Readiness Dimensions (D1-D6) and
generates publication-grade vector figures for the manuscript:
  - Fig 1: Conceptual Reference Architecture & Decoupled Control-Analytics Loop
  - Fig 2: Multi-Dimensional Evidence Readiness Heatmap & Literature Benchmark Comparison
"""

from pathlib import Path
import json
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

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
    "axes.titlesize": 10.2,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

DIMENSIONS = [
    "D1: Measurement\nValidity & Drift",
    "D2: Decision-Oriented\nModel Evaluation",
    "D3: Offline & Fault-\nRecovery Testing",
    "D4: Embedded Resource\n& Timing Budget",
    "D5: Lifecycle TCO &\nMaintenance Records",
    "D6: Open Artifacts &\nProvenance Audit",
]

STUDIES = [
    ("Mohd Jais et al. (2024)", "jais2024", "Tank (Seabass)", [3, 2, 0, 1, 1, 2], "3-mo low-cost vs. reference sensor regression"),
    ("Malandrakis (2025)", "malandrakis2025", "RAS", [2, 0, 1, 2, 2, 3], "1-mo cost-effective RAS monitoring & cloud alert"),
    ("Nuangpirom et al. (2025)", "nuangpirom2025", "Pond (Tilapia)", [1, 3, 1, 2, 1, 2], "ESP32 edge ML DO prediction (MLR/DTR/RFR)"),
    ("Shi et al. (2018)", "shi2018", "Pond WSN", [2, 2, 1, 1, 0, 1], "Multi-sensor support-degree data fusion"),
    ("Gao et al. (2019)", "gao2019", "Freshwater Pond", [2, 2, 1, 1, 1, 1], "IoT DO forecasting + equipment control workflow"),
    ("Chen et al. (2022)", "chen2022", "Fish Farm", [1, 1, 0, 1, 1, 1], "Wireless water-quality sensing & server display"),
    ("Yang et al. (2024)", "yang2024", "Factory RAS", [2, 3, 1, 1, 2, 1], "Deep learning precise aeration vs. manual/threshold"),
    ("Li et al. (2024)", "li2024", "Inland Fishpond", [2, 3, 1, 1, 1, 2], "WRF weather model + IoT cold-snap warning"),
    ("Mindara et al. (2025)", "mindara2025", "Pond / Lab", [2, 1, 0, 1, 0, 1], "Two-point DO calibration & 6-point comparison"),
    ("Fernandes et al. (2025)", "fernandes2025", "Aquatic Probe", [2, 0, 1, 2, 2, 3], "Open-hardware multiparametric aquatic probe"),
    ("Quevy et al. (2023)", "quevy2023", "Autonomous Buoy", [2, 0, 2, 3, 2, 3], "Long-term low-cost buoy with power profiling"),
    ("Hassan et al. (2019)", "hassan2019", "Marine Pen", [2, 0, 2, 2, 1, 2], "Acoustic fish telemetry + LoRaWAN link testing"),
    ("Wang et al. (2026)", "wang2026", "Marine Vision", [1, 3, 0, 3, 0, 2], "Edge sick-fish visual detection benchmark"),
    ("Slongo et al. (2024)", "slongo2024", "Controlled Bench", [3, 1, 0, 1, 2, 2], "19 low-cost water sensors vs. reference probe"),
    ("Samuelsson et al. (2019)", "samuelsson2019", "Wastewater DO", [3, 2, 2, 1, 1, 2], "Active fault detection in fouled DO probes"),
]


def run_literature_audit():
    matrix = np.array([s[3] for s in STUDIES], dtype=float)

    csv_path = RESULTS_DIR / "literature_readiness_matrix.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Study", "RefKey", "Environment", "D1_Measurement", "D2_ModelEval",
                         "D3_FaultRecovery", "D4_ResourceBudget", "D5_LifecycleTCO", "D6_Traceability", "Notes"])
        for s in STUDIES:
            writer.writerow([s[0], s[1], s[2], *s[3], s[4]])

    dim_means = matrix.mean(axis=0)
    dim_ge2 = (matrix >= 2).sum(axis=0) / len(STUDIES) * 100.0
    dim_eq3 = (matrix == 3).sum(axis=0) / len(STUDIES) * 100.0

    summary = {
        "study_count": len(STUDIES),
        "note": "Single-analyst descriptive coding of 15 purposive anchors; no screened denominator, independent second rater or field-prevalence inference.",
        "dimensions": {
            DIMENSIONS[i].replace("\n", " "): {
                "mean_score_0_to_3": round(float(dim_means[i]), 2),
                "pct_evaluated_ge_2": round(float(dim_ge2[i]), 1),
                "pct_rigorous_eq_3": round(float(dim_eq3[i]), 1),
                "count_evaluated_ge_2": int((matrix[:,i]>=2).sum()),
                "count_rigorous_eq_3": int((matrix[:,i]==3).sum()),
            }
            for i in range(len(DIMENSIONS))
        },
        "nuangpirom2025_benchmark": {
            "source_doi": "10.3390/s25196159",
            "models": ["MLR (Deployed on ESP32)", "DTR", "RFR"],
            "MAE_mgL": [0.2999, 0.2416, 0.1842],
            "RMSE_mgL": [0.3711, 0.3924, 0.2725],
        }
    }
    (RESULTS_DIR / "literature_audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # ==========================================================================
    # Figure 2: Multi-panel Literature Evidence Readiness Heatmap + Nuangpirom Benchmark
    # ==========================================================================
    fig = plt.figure(figsize=(11.6, 5.8))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.5, 1.05], wspace=0.34)

    ax0 = fig.add_subplot(gs[0, 0])
    cmap = plt.cm.YlGnBu
    im = ax0.imshow(matrix, cmap=cmap, vmin=0, vmax=3, aspect="auto")

    ax0.set_xticks(np.arange(len(DIMENSIONS)))
    ax0.set_xticklabels(DIMENSIONS, rotation=26, ha="right", fontsize=8.2, fontweight="bold")
    ax0.set_yticks(np.arange(len(STUDIES)))
    ax0.set_yticklabels([f"{s[0]} [{s[2]}]" for s in STUDIES], fontsize=8.2)

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = int(matrix[i, j])
            color = "white" if val >= 2 else "#1B263B"
            ax0.text(j, i, f"{val}", ha="center", va="center", color=color, fontsize=8.5, fontweight="bold")

    ax0.set_title("(a) Documented Evidence Depth Across Purposive Literature Anchors\n(0=Unestablished/NR, 1=Specified, 2=Component Test, 3=Integrated/Field-Referenced)",
                  fontsize=9.3, fontweight="bold", pad=10)
    cbar = fig.colorbar(im, ax=ax0, ticks=[0, 1, 2, 3], fraction=0.035, pad=0.03)
    cbar.ax.set_yticklabels(["0: Unestablished", "1: Specified", "2: Component", "3: Ref/Field"], fontsize=7.8)

    gs_right = gs[0, 1].subgridspec(2, 1, height_ratios=[1.05, 1.0], hspace=0.50)
    ax1 = fig.add_subplot(gs_right[0, 0])
    x = np.arange(len(DIMENSIONS))
    short_dims = ["D1\n(Meas.)", "D2\n(Model)", "D3\n(Fault)", "D4\n(Res.)", "D5\n(TCO)", "D6\n(Trace.)"]
    w = 0.36
    b1 = ax1.bar(x - w/2, (matrix>=2).sum(axis=0), width=w, color="#457B9D", edgecolor="#1D3557", label="Score >= 2 (Component+)")
    b2 = ax1.bar(x + w/2, (matrix==3).sum(axis=0), width=w, color="#E63946", edgecolor="#1D3557", label="Score = 3 (Field/Ref Verified)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_dims, fontsize=8.0, fontweight="bold")
    ax1.set_ylabel("Coded documents (out of 15)", fontsize=8.8)
    ax1.set_ylim(0, 16)
    ax1.set_yticks([0,3,6,9,12,15])
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.set_title("(b) Single-Analyst Counts: 15 Selected Documents", fontsize=9.4, fontweight="bold")
    ax1.legend(loc="upper right", frameon=True, fontsize=7.6)
    for bar in b1:
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + .3, f"{bar.get_height():.0f}",
                 ha="center", va="bottom", fontsize=7.2, color="#1D3557")
    for bar in b2:
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + .3, f"{bar.get_height():.0f}",
                 ha="center", va="bottom", fontsize=7.2, color="#9B1B26", fontweight="bold")

    ax2 = fig.add_subplot(gs_right[1, 0])
    models = ["MLR\n(Deployed on ESP32)", "DTR\n(Offline Benchmark)", "RFR\n(Highest Accuracy)"]
    mae = [0.2999, 0.2416, 0.1842]
    rmse = [0.3711, 0.3924, 0.2725]
    xm = np.arange(len(models))
    b_mae = ax2.bar(xm - w/2, mae, width=w, color="#2A9D8F", edgecolor="#1D3557", label="MAE (mg/L)")
    b_rmse = ax2.bar(xm + w/2, rmse, width=w, color="#E9C46A", edgecolor="#1D3557", label="RMSE (mg/L)")
    ax2.set_xticks(xm)
    ax2.set_xticklabels(models, fontsize=8.0)
    ax2.set_ylabel("DO Error (mg/L)", fontsize=8.8)
    ax2.set_ylim(0, 0.49)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.set_title("(c) Accuracy vs. Embedded Selection (Data: Nuangpirom et al., 2025)", fontsize=9.1, fontweight="bold")
    ax2.legend(loc="upper right", frameon=True, fontsize=7.6)
    for bar in list(b_mae) + list(b_rmse):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.012, f"{bar.get_height():.3f}",
                 ha="center", va="bottom", fontsize=7.2)

    fig.savefig(FIG_DIR / "fig2_literature_readiness_audit.pdf")
    fig.savefig(FIG_DIR / "fig2_literature_readiness_audit.png")
    plt.close(fig)

    # ==========================================================================
    # Figure 1: Conceptual Reference Architecture & State-Gated Control Loop
    # ==========================================================================
    fig, ax = plt.subplots(figsize=(11.4, 5.8))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")

    def draw_box(x, y, w, h, title, items, facecolor="#F4F7FA", edgecolor="#1D3557", title_color="#1D3557", lw=1.35):
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.5,rounding_size=1.1",
                             facecolor=facecolor, edgecolor=edgecolor, linewidth=lw)
        ax.add_patch(box)
        ax.text(x + w/2, y + h - 2.3, title, ha="center", va="top", fontsize=8.4, fontweight="bold", color=title_color)
        for idx, line in enumerate(items):
            ax.text(x + w/2, y + h - 6.0 - idx*3.3, line, ha="center", va="top", fontsize=7.8, color="#222222")

    def draw_arrow(x1, y1, x2, y2, label="", style="-|>", color="#1D3557", dashed=False, text_offset=(0, 1.4)):
        ls = "--" if dashed else "-"
        arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=12,
                              color=color, linewidth=1.3, linestyle=ls)
        ax.add_patch(arr)
        if label:
            mx, my = (x1 + x2)/2 + text_offset[0], (y1 + y2)/2 + text_offset[1]
            ax.text(mx, my, label, ha="center", va="center", fontsize=7.5, color=color, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.9))

    ax.text(50, 59.8, "CONCEPTUAL REFERENCE ARCHITECTURE: DECOUPLED LOCAL PROTECTION vs. ADVISORY EDGE ANALYTICS",
            ha="center", va="center", fontsize=10.0, fontweight="bold", color="#1D3557")
    ax.text(50, 57.0, "Solid arrows: deterministic real-time protective path (zero cloud dependency)  |  Dashed arrows: advisory analytics, telemetry & maintenance loop",
            ha="center", va="center", fontsize=8.1, style="italic", color="#444444")

    # Top Row (Real-Time Protective Path): y from 33 to 50
    draw_box(2, 33, 27, 17, "1. PHYSICOCHEMICAL SENSING",
             ["DO, Temp, pH, EC (RS-485/Isolated)",
              "y_t = g(x_t, tau_foul) + b_t + eps_t",
              "Calibration version & timestamp",
              "Hardware excitation / warmup state"],
             facecolor="#EBF3F9", edgecolor="#1D3557")

    draw_box(36.5, 33, 27, 17, "2. QUALITY GATE & PARITY FILTER",
             ["Pre-dawn residual, second-half fit",
              "b_hat = A - x_eq; q in {0, 1, 2}",
              "Raw y < x_crit forces aeration",
              "Forecast advisory only while q = 0"],
             facecolor="#E8F4F8", edgecolor="#1D3557")

    draw_box(71, 33, 27, 17, "3. PROTECTIVE CONTROLLER",
             ["Deterministic MCU watchdog loop",
              "Quality-aware hysteresis policy",
              "Conservative fallback on INVALID",
              "Current-transformer (CT) feedback"],
             facecolor="#FDF0ED", edgecolor="#9B1B26", title_color="#9B1B26")

    # Bottom Row (Advisory Analytics, Buffer/LPWAN, Remote MLOps): y from 8 to 25
    draw_box(2, 8, 27, 17, "4. PRIORITY BUFFER & LPWAN",
             ["Dual-partition non-volatile flash",
              "High-priority fault & cal provenance",
              "Heartbeat + state-change LoRaWAN",
              "Sequence ID & deduplication on rejoin"],
             facecolor="#F6F8FA", edgecolor="#457B9D")

    draw_box(36.5, 8, 27, 17, "5. EDGE ADVISORY ANALYTICS",
             ["Short-horizon DO forecast (1-3 h)",
              "Quantized model + input schema hash",
              "Provides early warning lead-time ONLY",
              "Cannot override low-DO safety floor"],
             facecolor="#F2F9F6", edgecolor="#2A9D8F", title_color="#1B6B63")

    draw_box(71, 8, 27, 17, "6. REMOTE CLOUD & MLOPS",
             ["Long-term archive & fleet dashboard",
              "Calibration / cleaning work-order log",
              "Staged model validation & rollback",
              "Unavailable during WAN outage"],
             facecolor="#F9F6F0", edgecolor="#8D6E63", title_color="#5D4037")

    # Horizontal arrows - Top row
    draw_arrow(29.3, 43.0, 36.2, 43.0, "Raw + Meta", text_offset=(0, 1.8))
    draw_arrow(63.8, 43.0, 70.7, 43.0, "Validated y_t", text_offset=(0, 1.8))
    draw_arrow(70.7, 37.5, 63.8, 37.5, "CT Status", color="#9B1B26", text_offset=(0, -1.8))

    # Middle corridor connections (y between 25 and 33)
    draw_arrow(46.0, 32.7, 46.0, 25.3, "Quality-gated inputs", dashed=True, color="#2A9D8F", text_offset=(-6.8, 0))
    draw_arrow(56.0, 25.3, 76.0, 32.7, "Advisory pre-aeration", dashed=True, color="#2A9D8F", text_offset=(7.2, -0.8))
    draw_arrow(39.0, 32.7, 20.0, 25.3, "Versioned logs & alerts", color="#457B9D", text_offset=(-6.8, 0.8))

    # Bottom row horizontal arrows
    draw_arrow(29.3, 16.5, 36.2, 16.5, "Local replay", dashed=True, color="#457B9D", text_offset=(0, 1.8))
    draw_arrow(70.7, 16.5, 63.8, 16.5, "Verified model", dashed=True, color="#8D6E63", text_offset=(0, 1.8))

    # Outer Top Corridor: Physical probe cleaning & reference check (Box 6 right edge -> x=99.3 -> y=53.6 -> Box 1)
    ax.plot([98.0, 99.3, 99.3, 15.5], [16.5, 16.5, 53.6, 53.6], linestyle="--", color="#5D4037", lw=1.25)
    draw_arrow(15.5, 53.6, 15.5, 50.3, "", dashed=True, color="#5D4037")
    ax.text(53.5, 54.4, "Physical probe cleaning, reference instrument check & calibration reset (resets b_t)",
            ha="center", va="center", fontsize=7.6, fontweight="bold", color="#5D4037",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.9))

    # Outer Bottom Corridor: Intermittent WAN / LoRaWAN Gateway (Box 4 -> Bottom corridor y=3.2 -> Box 6)
    ax.plot([15.5, 15.5, 84.5], [7.7, 3.2, 3.2], linestyle="--", color="#8D6E63", lw=1.25)
    draw_arrow(84.5, 3.2, 84.5, 7.7, "", dashed=True, color="#8D6E63")
    ax.text(50.0, 2.0, "Intermittent WAN / LoRaWAN Gateway Telemetry & Heartbeat Sync (Tolerates Outages)",
            ha="center", va="center", fontsize=7.6, fontweight="bold", color="#8D6E63",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.9))

    fig.savefig(FIG_DIR / "fig1_architecture_readiness.pdf")
    fig.savefig(FIG_DIR / "fig1_architecture_readiness.png")
    plt.close(fig)
    print("[Module 1] Literature audit & Fig 1-2 generated successfully.")
    return summary


if __name__ == "__main__":
    run_literature_audit()
