"""
Module 2: Coupled pond DO, biofouling, and closed-loop aeration policies
=======================================================================
30-day mechanistic simulation at a 5-minute step.

Design rules enforced here (Full Length Article scenario study):
- No controller observes the latent fouling bias b(t).
- The linear forecast is fit only on clean-sensor trajectories.
- Every policy in a paired comparison receives the same exogenous scenario
  (weather, outages, noise, realized drift) and the same cleaning calendar.
- The proposed gate estimates bias from the second half of the pre-dawn
  aeration window (0.50 h to 1.25 h) at the nominal transfer coefficient.
  The plant's K_aer is perturbed, so the estimator is not an exact twin.
- Quality state q is 0, 1, or 2 from |b_hat|. The forecast may request
  aeration only while q = 0. A negative residual is clamped at -gamma2.
  A raw reading below 3.0 mg/L forces the aerator on.
- An identification-pulse ablation applies the same forced aeration window
  but still controls on the raw reading, so the pulse's oxygen input is not
  credited to debiasing.
"""

from pathlib import Path
import json
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if not np.isfinite(val) else val
    if isinstance(obj, (np.integer,)):
        return int(obj)
    return obj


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
    "axes.titlesize": 10.0,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

SEED = 20261019
DT_HOURS = 5.0 / 60.0
STEPS_PER_DAY = int(round(24.0 / DT_HOURS))  # 288
DAYS = 30
TOTAL_STEPS = DAYS * STEPS_PER_DAY
HORIZON_STEPS = 18  # 1.5 h forecast
RIDGE = 0.05

DO_CRIT = 3.0
DO_ON = 3.6
DO_OFF = 5.2
FALSE_AER_LEVEL = 5.4
AERATOR_KW = 2.2
GAMMA1 = 0.36
GAMMA2 = 0.72
DELTA_GUARD = 1.15
FIT_SKIP_H = 0.50
B_MAX = 2.2
TAU0 = 0.08
ALPHA_TAU = 0.042
TAU_CAP = 0.63
SIGMA0 = 0.05
ALPHA_SIGMA = 0.0016  # (mg/L)^2 per day, added to variance
KLA_NOM = 0.045
KAER_NOM = 0.52
R_NOM = 0.44
P_MAX_NOM = 1.18
SALINITY_FACTOR = 0.94

# Scenario loss weights. These are accounting weights, not a field mortality price.
C_HYP_USD = 1.50       # USD per (mg/L · h) below 3.0 mg/L
C_KWH_USD = 0.12       # USD/kWh
C_SWITCH_USD = 0.04    # USD per contactor transition

POLICIES = [
    ("cloud_ar", "Cloud linear forecast"),
    ("naive_edge_ar", "On-node linear forecast"),
    ("local_threshold", "Local hysteresis"),
    ("ident_pulse", "Pulse ablation (raw y)"),
    ("proposed", "Equilibrium-gated control"),
]


def freshwater_do_sat(temp_c):
    """Approximate freshwater saturation (mg/L), then a constant 10 ppt factor."""
    tw = temp_c
    return (14.62 - 0.3898 * tw + 0.006969 * (tw ** 2) - 0.00005897 * (tw ** 3)) * SALINITY_FACTOR


def draw_scenario(rng, drift_mode, drift_rate0=None, p_max=None, k_aer_scale=1.0, perturb_gain=True):
    t_hours = np.arange(TOTAL_STEPS) * DT_HOURS
    hour_of_day = t_hours % 24.0
    temp_w = 28.5 + 2.2 * np.sin(2 * np.pi * (hour_of_day - 9.0) / 24.0)
    temp_w = temp_w + rng.normal(0.0, 0.15, TOTAL_STEPS)
    do_sat = freshwater_do_sat(temp_w)

    solar_factor = np.ones(TOTAL_STEPS)
    n_cloud = int(rng.integers(4, 7))
    for _ in range(n_cloud):
        start_day = int(rng.integers(1, DAYS - 2))
        dur = int(rng.integers(int(18 / DT_HOURS), int(42 / DT_HOURS)))
        s_idx = start_day * STEPS_PER_DAY + int(rng.integers(0, STEPS_PER_DAY // 2))
        e_idx = min(TOTAL_STEPS, s_idx + dur)
        solar_factor[s_idx:e_idx] *= float(rng.uniform(0.28, 0.50))

    wan_up = np.ones(TOTAL_STEPS, dtype=bool)
    n_out = int(rng.integers(15, 22))
    for _ in range(n_out):
        s_idx = int(rng.integers(12, TOTAL_STEPS - 120))
        dur = int(rng.integers(int(2.5 / DT_HOURS), int(9.5 / DT_HOURS)))
        wan_up[s_idx:min(TOTAL_STEPS, s_idx + dur)] = False

    if drift_mode == "positive":
        sign = 1.0
    elif drift_mode == "negative":
        sign = -1.0
    elif drift_mode == "none":
        sign = 0.0
    else:
        sign = float(rng.choice([-1.0, 1.0]))

    if drift_rate0 is None:
        drift_rate0 = float(rng.uniform(0.14, 0.19))
    # λ such that db/dt at t=0 equals the stated initial rate. No hidden divisor.
    lam = float(drift_rate0) / B_MAX
    gain_noise = float(rng.uniform(0.85, 1.15)) if perturb_gain else 1.0
    photo_noise = float(rng.uniform(0.92, 1.08)) if perturb_gain else 1.0
    k_aer_true = KAER_NOM * float(k_aer_scale) * gain_noise
    p_max_true = (P_MAX_NOM if p_max is None else float(p_max)) * photo_noise

    return {
        "t_hours": t_hours,
        "hour_of_day": hour_of_day,
        "temp_w": temp_w,
        "do_sat": do_sat,
        "solar_factor": solar_factor,
        "wan_up": wan_up,
        "proc_noise": rng.normal(0.0, 0.02, TOTAL_STEPS),
        "meas_noise": rng.normal(0.0, 1.0, TOTAL_STEPS),
        "drift_sign": sign,
        "drift_rate0": float(drift_rate0),
        "lambda_foul": lam,
        "k_aer_true": k_aer_true,
        "p_max_true": p_max_true,
        "wan_down_fraction": float(np.mean(~wan_up)),
    }


def _features(y_now, y_lag1, y_lag2, hod, u_now):
    ang = 2.0 * np.pi * hod / 24.0
    return np.array([1.0, y_now, y_lag1, y_lag2, np.sin(ang), np.cos(ang), u_now], dtype=float)


def train_clean_ar(seed):
    """Fit a 1.5 h linear forecast on a clean sensor. The fit never sees b(t)."""
    rng = np.random.default_rng(seed)
    scenario = draw_scenario(rng, drift_mode="none", drift_rate0=0.0, p_max=P_MAX_NOM, k_aer_scale=1.0)
    # Freeze plant gain at the nominal value for the training pond.
    scenario["k_aer_true"] = KAER_NOM
    scenario["p_max_true"] = P_MAX_NOM
    scenario["drift_sign"] = 0.0
    out = rollout(scenario, "local_threshold", clean_interval_days=1.0e9, coef=None)
    y = out["y"]
    u = out["u"]
    hod = scenario["hour_of_day"]
    rows = []
    targets = []
    for k in range(12, TOTAL_STEPS - HORIZON_STEPS):
        rows.append(_features(y[k], y[k - 6], y[k - 12], hod[k], u[k]))
        targets.append(y[k + HORIZON_STEPS])
    x_mat = np.vstack(rows)
    y_vec = np.asarray(targets)
    # Last 4 days held out.
    split = int(x_mat.shape[0] * (DAYS - 4) / DAYS)
    x_tr, y_tr = x_mat[:split], y_vec[:split]
    x_te, y_te = x_mat[split:], y_vec[split:]
    penalty = np.eye(x_tr.shape[1]) * RIDGE
    penalty[0, 0] = 0.0
    coef = np.linalg.solve(x_tr.T @ x_tr + penalty, x_tr.T @ y_tr)
    pred = x_te @ coef
    mae = float(np.mean(np.abs(pred - y_te)))
    rmse = float(np.sqrt(np.mean((pred - y_te) ** 2)))
    return coef, {"clean_holdout_mae_mg_l": round(mae, 4), "clean_holdout_rmse_mg_l": round(rmse, 4),
                  "n_train": int(split), "n_holdout": int(len(y_te)),
                  "coefficients": [round(float(c), 5) for c in coef]}


def _gate_law(q, b_hat):
    """Map quality state to the compensation actually applied.

    q = 0 keeps the forecast advisory. q = 1 debias only. q = 2 adds a
    positive-bias guardband and refuses an unbounded negative correction,
    which is the direction in which membrane lag biases the extrapolator.
    """
    if q == 0:
        return float(b_hat), DO_ON, True
    if q == 1:
        return float(b_hat), DO_ON, False
    if b_hat > GAMMA2:
        return float(b_hat), DO_ON + DELTA_GUARD, False
    if b_hat < -GAMMA2:
        return float(-GAMMA2), DO_ON, False
    return float(b_hat), DO_ON, False


def _forecast(y, u_prev, hod, k, coef):
    if coef is None or k < 12:
        return float(y[k])
    feat = _features(y[k], y[k - 6], y[k - 12], hod, u_prev)
    return float(feat @ coef)


def rollout(scenario, policy, clean_interval_days, coef, supervisor=None):
    """Pond rollout with optional observation stress and control supervision.

    supervisor receives measurements and candidate commands only, never latent
    x/b/K. Optional equal-volume layers are a structural stress model, not a
    calibrated hydrodynamic extension. Existing scenario keys preserve outputs.
    """
    hod = scenario["hour_of_day"]
    do_sat = scenario["do_sat"]
    solar = scenario["solar_factor"]
    wan_up = scenario["wan_up"]
    proc = scenario["proc_noise"]
    meas = scenario["meas_noise"]
    sign = scenario["drift_sign"]
    lam = scenario["lambda_foul"]
    k_aer = scenario["k_aer_true"]
    p_max = scenario["p_max_true"]

    x = np.zeros(TOTAL_STEPS)
    x_lag = np.zeros(TOTAL_STEPS)
    y = np.zeros(TOTAL_STEPS)
    b = np.zeros(TOTAL_STEPS)
    u = np.zeros(TOTAL_STEPS)
    u_diag = np.zeros(TOTAL_STEPS)
    b_hat_tr = np.zeros(TOTAL_STEPS)
    q_state = np.zeros(TOTAL_STEPS, dtype=int)
    raw_y = np.zeros(TOTAL_STEPS)
    bottom = np.zeros(TOTAL_STEPS) if 'two_layer_exchange' in scenario else None

    x[0] = 5.8
    x_lag[0] = 5.8
    y[0] = 5.8
    raw_y[0] = 5.8
    if bottom is not None: bottom[0] = 5.8

    time_since_clean = 0.0
    aerator_on = 0
    remote_cmd = 0
    b_hat = 0.0
    last_update_day = -1
    aer_run_steps = 0
    y_at_aer_start = y[0]
    y_mid = None
    u[0] = 0

    for k in range(1, TOTAL_STEPS):
        time_since_clean += DT_HOURS / 24.0
        cleaned = False
        if time_since_clean >= clean_interval_days:
            time_since_clean = 0.0
            b_hat = 0.0
            cleaned = True

        h = float(hod[k])
        if 6.0 <= h <= 18.0:
            photo = p_max * solar[k] * np.sin(np.pi * (h - 6.0) / 12.0)
        else:
            photo = 0.0
        resp = R_NOM + 0.06 * np.sin(2 * np.pi * (h - 15.0) / 24.0)
        transfer = KLA_NOM + k_aer * aerator_on
        if bottom is None:
            # Rev1 refinement keeps the five-minute control/noise grid fixed.
            # The same additive interval disturbance is spread over substeps.
            substeps = int(scenario.get('plant_substeps', 1))
            state = x[k-1]
            for _ in range(substeps):
                state += ((photo-resp+transfer*(do_sat[k]-state))*DT_HOURS+proc[k])/substeps
            dx = ((photo-resp+transfer*(do_sat[k]-x[k-1]))*DT_HOURS+proc[k]) if substeps == 1 else state-x[k-1]
        else:
            exchange=scenario['two_layer_exchange']*(bottom[k-1]-x[k-1])
            dx = (2*photo-resp+2*transfer*(do_sat[k]-x[k-1])+exchange)*DT_HOURS+proc[k]
            bottom[k]=float(np.clip(bottom[k-1]+(-resp-exchange)*DT_HOURS+proc[k],.8,14.))
        xk = x[k - 1] + dx
        x[k] = float(np.clip(xk, 0.8, 14.0))

        sensed = bottom[k] if bottom is not None and scenario.get('probe_depth') == 'bottom' else x[k]
        if cleaned:
            x_lag[k] = sensed
        else:
            tau = min(TAU_CAP, TAU0 + ALPHA_TAU * time_since_clean)
            alpha = DT_HOURS / (tau + DT_HOURS)
            x_lag[k] = x_lag[k - 1] + alpha * (sensed - x_lag[k - 1])
            sensor_substeps = int(scenario.get('sensor_substeps', 1))
            if sensor_substeps > 1:
                lag = x_lag[k-1]
                previous_sensed = bottom[k-1] if bottom is not None and scenario.get('probe_depth') == 'bottom' else x[k-1]
                small_alpha = (DT_HOURS/sensor_substeps)/(tau+DT_HOURS/sensor_substeps)
                for j in range(1,sensor_substeps+1):
                    interpolated = previous_sensed+(sensed-previous_sensed)*j/sensor_substeps
                    lag += small_alpha*(interpolated-lag)
                x_lag[k] = lag

        bias = sign * B_MAX * (1.0 - np.exp(-lam * time_since_clean))
        b[k] = bias
        var = SIGMA0 ** 2 + ALPHA_SIGMA * time_since_clean
        y[k] = x_lag[k] + bias + np.sqrt(var) * meas[k]
        if 'measurement_offset' in scenario:
            y[k] += scenario['measurement_offset'][k]
        raw_y[k]=y[k]
        if not np.isfinite(y[k]): y[k]=y[k-1]

        # Duration uses the command already applied to the plant (u[k-1]).
        if u[k - 1] == 1:
            if aer_run_steps == 0:
                y_at_aer_start = y[k - 1]
                y_mid = None
            aer_run_steps += 1
            if abs(aer_run_steps * DT_HOURS - FIT_SKIP_H) < (0.5 * DT_HOURS):
                y_mid = float(y[k])
        else:
            aer_run_steps = 0
            y_mid = None

        day = int(scenario["t_hours"][k] // 24.0)
        # Fit only the second half of the pre-dawn window. The membrane lag in
        # Equation (2) makes the first half slower than a first-order pond
        # response; starting at 0.5 h reduces that bias. Nominal K_aer is used.
        t_on = aer_run_steps * DT_HOURS
        if (
            policy in ("proposed", "ident_pulse")
            and u[k - 1] == 1
            and y_mid is not None
            and h < 6.2
            and t_on >= 1.25
            and day != last_update_day
        ):
            k_hat = KLA_NOM + scenario.get('estimator_k_aer', KAER_NOM)
            dt_seg = t_on - FIT_SKIP_H
            decay = np.exp(-k_hat * dt_seg)
            denom = 1.0 - decay
            if denom > 0.15:
                asymptote = (y[k] - y_mid * decay) / denom
                x_eq = do_sat[k] - R_NOM / k_hat
                b_obs = float(np.clip(asymptote - x_eq, -2.6, 2.6))
                b_hat = 0.55 * b_hat + 0.45 * b_obs
                last_update_day = day

        y_hat = _forecast(y, aerator_on, h, k, coef)
        y_corr = y[k] - b_hat
        y_hat_corr = y_hat - b_hat
        abs_b = abs(b_hat)
        if abs_b > GAMMA2:
            q = 2
        elif abs_b > GAMMA1:
            q = 1
        else:
            q = 0
        q_state[k] = q
        b_hat_tr[k] = b_hat

        diag = 0
        if policy in ("proposed", "ident_pulse") and (day % 3 == 2) and (4.0 <= h < 5.25):
            diag = 1

        if policy == "cloud_ar":
            if wan_up[k]:
                if y_hat < DO_ON or y[k] < DO_ON:
                    remote_cmd = 1
                elif y[k] > DO_OFF and y_hat > DO_OFF:
                    remote_cmd = 0
            aerator_on = remote_cmd
        elif policy == "naive_edge_ar":
            if y_hat < DO_ON or y[k] < DO_ON:
                aerator_on = 1
            elif y_hat > DO_OFF and y[k] > DO_ON:
                aerator_on = 0
        elif policy == "local_threshold":
            if y[k] < DO_ON:
                aerator_on = 1
            elif y[k] > DO_OFF:
                aerator_on = 0
        elif policy == "ident_pulse":
            if y[k] < DO_ON or diag == 1:
                aerator_on = 1
            elif y[k] > DO_OFF and diag == 0:
                aerator_on = 0
        elif policy == "proposed":
            b_cmd, on_thr, allow_forecast = _gate_law(q, b_hat)
            off_thr = DO_OFF + 0.45 * (on_thr - DO_ON)
            y_corr = y[k] - b_cmd
            y_hat_corr = y_hat - b_cmd
            # Raw reading below the biological floor forces aeration. A negative
            # bias estimate is not allowed to clear that command.
            if y[k] < DO_CRIT or diag == 1:
                aerator_on = 1
            elif y_corr < on_thr or (allow_forecast and y_hat_corr < DO_ON and y_corr < 4.8):
                aerator_on = 1
            elif y_corr > off_thr and diag == 0:
                aerator_on = 0
        else:
            raise ValueError(policy)

        if supervisor is not None:
            aerator_on=int(supervisor(k,raw_y[k],aerator_on,b_hat,diag,u[k-1]))
        u[k] = aerator_on
        u_diag[k] = diag

    hypoxia = x < DO_CRIT
    episodes = 0
    in_ep = False
    ep_len = 0
    for flag in hypoxia:
        if flag:
            ep_len += 1
            if ep_len == 3 and not in_ep:
                episodes += 1
                in_ep = True
        else:
            in_ep = False
            ep_len = 0

    severity = float(np.sum(np.maximum(DO_CRIT - x, 0.0)) * DT_HOURS)
    hypoxia_h = float(np.sum(hypoxia) * DT_HOURS)
    false_h = float(np.sum((u == 1) & (x > FALSE_AER_LEVEL)) * DT_HOURS)
    aer_h = float(np.sum(u) * DT_HOURS)
    diag_h = float(np.sum((u_diag == 1) & (u == 1)) * DT_HOURS)
    energy = aer_h * AERATOR_KW
    switches = float(np.sum(np.abs(np.diff(u))))
    loss = C_HYP_USD * severity + C_KWH_USD * energy + C_SWITCH_USD * switches
    if np.std(b) > 1e-8 and np.std(b_hat_tr) > 1e-8:
        track_corr = float(np.corrcoef(b, b_hat_tr)[0, 1])
    else:
        track_corr = float("nan")

    return {
        "hypoxia_hours": hypoxia_h,
        "hypoxia_episodes": episodes,
        "severity_mg_l_h": severity,
        "false_aer_hours": false_h,
        "aer_hours": aer_h,
        "diag_hours": diag_h,
        "energy_kwh": energy,
        "switches": switches,
        "loss_usd": loss,
        "bias_track_corr": track_corr,
        "x": x,
        "y": y,
        "b": b,
        "u": u,
        "b_hat": b_hat_tr,
        "q": q_state,
        "raw_y": raw_y,
        "bottom_hypoxia_hours": float(np.sum(bottom<DO_CRIT)*DT_HOURS) if bottom is not None else None,
        "bottom": bottom,
    }


def _summarize(samples):
    arr = {key: np.array([s[key] for s in samples], dtype=float) for key in (
        "hypoxia_hours", "hypoxia_episodes", "severity_mg_l_h", "false_aer_hours",
        "energy_kwh", "switches", "loss_usd", "diag_hours", "bias_track_corr",
    )}
    out = {}
    for key, val in arr.items():
        finite = val[np.isfinite(val)]
        out[key + "_mean"] = round(float(np.mean(finite)), 2) if len(finite) else None
        out[key + "_sd"] = round(float(np.std(finite, ddof=1)), 2) if len(finite) > 1 else 0.0
    return out


def _paired_delta(a_samples, b_samples, field):
    delta = np.array([a[field] - b[field] for a, b in zip(a_samples, b_samples)], dtype=float)
    n = len(delta)
    mean = float(np.mean(delta))
    sd = float(np.std(delta, ddof=1))
    se = sd / np.sqrt(n)
    return {
        "mean": round(float(mean), 2),
        "sd": round(float(sd), 2),
        "ci95_low": round(float(mean - 1.96 * se), 2),
        "ci95_high": round(float(mean + 1.96 * se), 2),
        "n": int(n),
    }


def _run_block(n_mc, drift_mode, clean_days, coef, seed_offset, drift_rate0=None, p_max=None, k_aer_scale=1.0, perturb=True):
    bucket = {code: [] for code, _ in POLICIES}
    for i in range(n_mc):
        rng = np.random.default_rng(SEED + seed_offset + i * 17)
        scenario = draw_scenario(
            rng, drift_mode, drift_rate0=drift_rate0, p_max=p_max,
            k_aer_scale=k_aer_scale, perturb_gain=perturb,
        )
        for code, _ in POLICIES:
            bucket[code].append(rollout(scenario, code, clean_days, coef))
    summary = {code: _summarize(bucket[code]) for code, _ in POLICIES}
    ref = bucket["local_threshold"]
    paired = {}
    for code, _ in POLICIES:
        if code == "local_threshold":
            continue
        paired[code] = {
            "hypoxia_hours": _paired_delta(bucket[code], ref, "hypoxia_hours"),
            "false_aer_hours": _paired_delta(bucket[code], ref, "false_aer_hours"),
            "energy_kwh": _paired_delta(bucket[code], ref, "energy_kwh"),
            "loss_usd": _paired_delta(bucket[code], ref, "loss_usd"),
        }
    return summary, paired, bucket


def run_do_drift_simulation(n_main=200, n_sweep=80, n_sens=50):
    coef, ar_info = train_clean_ar(SEED + 7)
    summary_rows = []
    summary_dict = {"ar_model": ar_info, "loss_weights_usd": {
        "per_mg_l_h_below_3": C_HYP_USD, "per_kwh": C_KWH_USD, "per_switch": C_SWITCH_USD,
    }, "cleaning_days_main": 14.0, "design_notes": [
        "Common random numbers across policies.",
        "Identical cleaning calendar. The gate does not trigger extra cleaning.",
        "Forecast features exclude latent bias.",
        "Plant K_aer is perturbed by ±15% around 0.52/h; the gate uses 0.52/h.",
    ]}

    for d_i, drift_mode in enumerate(["positive", "negative", "mixed"]):
        summary, paired, _ = _run_block(n_main, drift_mode, 14.0, coef, seed_offset=10000 * (d_i + 1))
        summary_dict[drift_mode] = {"policies": summary, "paired_minus_hysteresis": paired}
        for code, label in POLICIES:
            row = {"drift_mode": drift_mode, "policy_code": code, "policy_label": label, "clean_days": 14}
            row.update(summary[code])
            summary_rows.append(row)

    clean_intervals = [3, 7, 10, 14, 21, 30]
    sweep = {}
    for s_i, t_clean in enumerate(clean_intervals):
        if t_clean == 14:
            # Same draws as Table 8. Do not re-sample this cadence.
            pos = summary_dict["positive"]["policies"]
            neg = summary_dict["negative"]["policies"]
            sweep["14"] = {
                "n": n_main,
                "source": "main_paired_block",
                "positive": pos,
                "negative_false_aer": {c: neg[c]["false_aer_hours_mean"] for c, _ in POLICIES},
                "negative_energy": {c: neg[c]["energy_kwh_mean"] for c, _ in POLICIES},
                "paired_positive_minus_hysteresis": summary_dict["positive"]["paired_minus_hysteresis"],
            }
            continue
        n_here = n_main if t_clean == 7 else n_sweep
        # Day-7 uses its own seed block at the main sample size so Profile I
        # in the cost study is not an N=80 side experiment.
        offset = 70000 if t_clean == 7 else 200000 + 1000 * s_i
        summary, paired, _ = _run_block(
            n_here, "positive", float(t_clean), coef, seed_offset=offset,
        )
        summary_neg, _, _ = _run_block(
            n_here, "negative", float(t_clean), coef, seed_offset=offset + 50000,
        )
        sweep[str(t_clean)] = {
            "n": n_here,
            "source": "operating_point" if t_clean == 7 else "cadence_curve",
            "positive": summary,
            "negative_false_aer": {c: summary_neg[c]["false_aer_hours_mean"] for c, _ in POLICIES},
            "negative_energy": {c: summary_neg[c]["energy_kwh_mean"] for c, _ in POLICIES},
            "paired_positive_minus_hysteresis": paired,
        }
    summary_dict["cleaning_sweep"] = sweep
    summary_dict["design_notes"].append(
        "The 7-day and 14-day points use N=200. Other cleaning cadences on Figure 3(c) use N=80."
    )

    sens = {"drift_rate0": {}, "p_max": {}, "k_aer_scale": {}}
    for j, rate in enumerate([0.05, 0.16, 0.30]):
        summary, _, _ = _run_block(
            n_sens, "positive", 14.0, coef, seed_offset=400000 + 100 * j,
            drift_rate0=rate, perturb=False,
        )
        sens["drift_rate0"][str(rate)] = {c: summary[c]["hypoxia_hours_mean"] for c, _ in POLICIES}
    for j, pmax in enumerate([0.85, 1.18, 1.50]):
        summary, _, _ = _run_block(
            n_sens, "positive", 14.0, coef, seed_offset=410000 + 100 * j, p_max=pmax, perturb=False,
        )
        sens["p_max"][str(pmax)] = {c: summary[c]["hypoxia_hours_mean"] for c, _ in POLICIES}
    for j, scale in enumerate([0.70, 1.00, 1.30]):
        summary, _, _ = _run_block(
            n_sens, "positive", 14.0, coef, seed_offset=420000 + 100 * j, k_aer_scale=scale, perturb=False,
        )
        sens["k_aer_scale"][str(scale)] = {c: summary[c]["hypoxia_hours_mean"] for c, _ in POLICIES}
    summary_dict["sensitivity_hypoxia_h"] = sens

    with open(RESULTS_DIR / "do_drift_control_summary.csv", "w", newline="", encoding="utf-8") as f:
        fields = list(summary_rows[0].keys())
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary_rows)

    # Illustrative traces use one predeclared seed, not a searched worst case.
    rng_trace = np.random.default_rng(42)
    scenario = draw_scenario(rng_trace, "positive")
    trace_naive = rollout(scenario, "naive_edge_ar", 14.0, coef)
    trace_prop = rollout(scenario, "proposed", 14.0, coef)
    trace_thr = rollout(scenario, "local_threshold", 14.0, coef)

    _plot(summary_dict, sweep, scenario, trace_naive, trace_prop, trace_thr)
    (RESULTS_DIR / "do_drift_control_summary.json").write_text(
        json.dumps(_jsonable(summary_dict), indent=2), encoding="utf-8",
    )
    print("[Module 2] DO drift and control simulation completed.")
    return _jsonable(summary_dict), _jsonable(sweep)


def _plot(summary_dict, sweep, scenario, trace_naive, trace_prop, trace_thr):
    fig = plt.figure(figsize=(11.6, 7.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], width_ratios=[1.15, 1.0], hspace=0.42, wspace=0.30)

    ax0 = fig.add_subplot(gs[0, :])
    t_days = scenario["t_hours"] / 24.0
    s_idx = 4 * STEPS_PER_DAY
    e_idx = 20 * STEPS_PER_DAY
    sl = slice(s_idx, e_idx)
    ax0.plot(t_days[sl], trace_thr["y"][sl], color="#E76F51", lw=0.8, alpha=0.75, label="Raw probe under hysteresis")
    ax0.plot(t_days[sl], trace_thr["x"][sl], color="#E76F51", lw=1.15, ls="--", label="True DO, hysteresis")
    ax0.plot(t_days[sl], trace_naive["x"][sl], color="#9B1B26", lw=1.05, ls=":", label="True DO, on-node forecast")
    ax0.plot(t_days[sl], trace_prop["x"][sl], color="#1D3557", lw=1.35, label="True DO, equilibrium-gated")
    ax0.axhline(DO_CRIT, color="#D62828", lw=1.1, ls=":", label="Hypoxia floor 3.0 mg/L")
    ax0.axvline(14.0, color="#2A9D8F", lw=1.2, ls="-.", label="Scheduled clean, all policies")
    ax0.set_xlim(4, 20)
    ax0.set_ylim(1.0, 11.8)
    ax0.set_xlabel("Simulation time (days)")
    ax0.set_ylabel("Dissolved oxygen (mg/L)")
    ax0.set_title("(a) One paired realization under positive drift (seed 42, clean on day 14)", fontweight="bold")
    ax0.legend(loc="upper right", ncol=3, fontsize=7.4, frameon=True)
    ax0.grid(True, ls="--", alpha=0.35)

    ax1 = fig.add_subplot(gs[1, 0])
    codes = [c for c, _ in POLICIES]
    labels = ["Cloud\nforecast", "On-node\nforecast", "Local\nhysteresis", "Pulse\nablation", "Equilibrium\ngate"]
    hyp = [summary_dict["positive"]["policies"][c]["hypoxia_hours_mean"] for c in codes]
    hyp_sd = [summary_dict["positive"]["policies"][c]["hypoxia_hours_sd"] for c in codes]
    fa = [summary_dict["negative"]["policies"][c]["false_aer_hours_mean"] for c in codes]
    fa_sd = [summary_dict["negative"]["policies"][c]["false_aer_hours_sd"] for c in codes]
    x_pos = np.arange(len(codes))
    w = 0.38
    b1 = ax1.bar(x_pos - w / 2, hyp, width=w, yerr=hyp_sd, capsize=2.5, color="#E63946", edgecolor="#1D3557",
                 label="Hypoxia h/30 d, positive drift")
    b2 = ax1.bar(x_pos + w / 2, fa, width=w, yerr=fa_sd, capsize=2.5, color="#457B9D", edgecolor="#1D3557",
                 label="False aeration h/30 d, negative drift")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(labels, fontsize=7.6)
    ax1.set_ylabel("Hours per 30 days")
    ax1.set_title("(b) Paired policies, same 14-day clean (mean ± SD)", fontweight="bold")
    ax1.legend(fontsize=7.2, frameon=True, loc="upper right")
    ax1.grid(axis="y", ls="--", alpha=0.4)
    top = max(max(h + s for h, s in zip(hyp, hyp_sd)), max(f + s for f, s in zip(fa, fa_sd)))
    ax1.set_ylim(0, top * 1.28)

    ax2 = fig.add_subplot(gs[1, 1])
    styles = {
        "cloud_ar": ("--^", "#457B9D", "Cloud forecast"),
        "naive_edge_ar": ("-s", "#E63946", "On-node forecast"),
        "local_threshold": ("--v", "#E76F51", "Hysteresis"),
        "ident_pulse": (":d", "#6D597A", "Pulse ablation"),
        "proposed": ("-o", "#2A9D8F", "Equilibrium gate"),
    }
    xs = np.array([int(k) for k in sweep.keys()])
    for code, (fmt, color, lab) in styles.items():
        ys = [sweep[str(int(t))]["positive"][code]["hypoxia_hours_mean"] for t in xs]
        ax2.plot(xs, ys, fmt, color=color, lw=1.5, label=lab)
    ax2.set_xlabel("Cleaning interval (days), applied to every policy")
    ax2.set_ylabel("Hypoxia hours / 30 days")
    ax2.set_title("(c) Positive drift versus cleaning interval", fontweight="bold")
    ax2.set_xticks(xs)
    ax2.grid(True, ls="--", alpha=0.4)
    ax2.legend(fontsize=7.0, frameon=True, loc="upper left")

    fig.savefig(FIG_DIR / "fig3_do_drift_control_simulation.pdf")
    fig.savefig(FIG_DIR / "fig3_do_drift_control_simulation.png")
    plt.close(fig)


if __name__ == "__main__":
    run_do_drift_simulation()
