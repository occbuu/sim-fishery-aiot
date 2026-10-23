"""Causal diagnostic prototype. No hardware actuation; all limits require commissioning."""
from collections import deque
import math
import numpy as np
from sklearn.ensemble import IsolationForest


def features(y, temp, command, current):
    """Only present/past measurements, never injected labels or latent true DO."""
    y = np.asarray(y)
    delta = np.r_[0., np.diff(y)]
    return np.column_stack([y, temp, delta, command, current, current-command*5.])


class ResidualDetector:
    """One-step ARX residual, clean-fit scale, frozen weights and two-sided CUSUM."""
    def fit(self, y, temp, command):
        x = np.column_stack([np.ones(len(y)-1), y[:-1], temp[1:], command[:-1]])
        self.coef = np.linalg.lstsq(x, y[1:], rcond=None)[0]
        r = y[1:] - x @ self.coef
        self.center = float(np.median(r))
        self.scale = max(.02, float(1.4826*np.median(abs(r-self.center))))
        return self

    def scores(self, y, temp, command):
        x = np.column_stack([np.ones(len(y)-1), y[:-1], temp[1:], command[:-1]])
        z = np.r_[0., (y[1:]-x@self.coef-self.center)/self.scale]
        out, pos, neg = [], 0., 0.
        for v in z:
            pos, neg = max(0., pos+v-.5), max(0., neg-v-.5)
            out.append(max(pos, neg))
        return abs(z), np.asarray(out)

    def innovations(self, y, temp, command):
        x = np.column_stack([np.ones(len(y)-1), y[:-1], temp[1:], command[:-1]])
        return np.r_[0., (y[1:]-x@self.coef-self.center)/self.scale]


class DiagnosticMonitor:
    """Streaming rule layer; returns hypotheses, not confirmed root causes.

    Missing input is unknown, never healthy. Motor checks have a two-sample
    grace after each command transition. Alerts are latched by the caller.
    """
    def __init__(self):
        self.window = deque(maxlen=12)
        self.last_command = None
        self.age = 0

    def update(self, do, command, current, battery=12., age_seconds=0.):
        reasons = []
        if age_seconds > 600:
            reasons.append('stale_telemetry')
        if not all(math.isfinite(v) for v in (do, current, battery)):
            return reasons + ['invalid_measurement']
        if do < 0 or do > 20:
            reasons.append('sensor_range')
        self.window.append(do)
        if len(self.window) == 12 and max(self.window)-min(self.window) < .002:
            reasons.append('sensor_stuck_suspected')
        if command != self.last_command:
            self.age = 0
            self.last_command = command
        self.age += 1
        if self.age > 2:
            if command and current < 1.:
                reasons.append('actuator_no_load_suspected')
            if not command and current > 1.:
                reasons.append('contactor_stuck_on_suspected')
            if command and current > 8.:
                reasons.append('overcurrent_suspected')
        if battery < 10.8:
            reasons.append('battery_low')
        if do < 3.:
            reasons.append('hypoxia_protection_request')
        return reasons


def fit_forest(x, seed=20261021):
    return IsolationForest(n_estimators=100, max_samples=256,
                           random_state=seed, n_jobs=1).fit(x)


def persistence(flags, hits=3, window=5):
    """Causal k-of-n ablation. Single-sample spikes are intentionally not preserved."""
    history=deque(maxlen=window)
    output=[]
    for value in flags:
        history.append(bool(value))
        output.append(sum(history)>=hits)
    return np.asarray(output)


class ManagedAlarm:
    """Bounded CUSUM + temporal consensus; protection bypasses notification filtering.

    All parameters fixed before test replay. Isolated extreme innovations produce
    a diagnostic event, clear CUSUM and inhibit the next innovation echo. Their
    notification is rate-limited independently. CUSUM is reset on each crossing;
    score input is clipped to +/-3. Three of five votes assert an advisory state;
    three quiet votes clear it. No training/adaptation occurs during a replay.
    """
    def __init__(self, cusum_threshold, cooldown=12):
        self.threshold=cusum_threshold
        self.cooldown=cooldown
        self.pos=self.neg=0.
        self.votes=deque(maxlen=5)
        self.active=False
        self.quiet=0
        self.echo=0
        self.since_notice=cooldown

    def update(self, z, forest_vote=False, hard=False):
        self.since_notice+=1
        spike=abs(z)>8 and self.echo==0 and not hard
        if spike or hard:
            self.pos=self.neg=0.
            self.votes.clear()
            self.active=False
            self.quiet=0
            self.echo=2
            vote=False
        elif self.echo:
            self.echo-=1
            self.pos=self.neg=0.
            vote=False
        else:
            clipped=float(np.clip(z,-3,3))
            self.pos=max(0.,self.pos+clipped-.5)
            self.neg=max(0.,self.neg-clipped-.5)
            evidence=max(self.pos,self.neg)
            crossing=evidence>self.threshold
            if crossing: self.pos=self.neg=0.
            vote=bool(evidence>self.threshold*.5 or forest_vote)
        self.votes.append(vote)
        if sum(self.votes)>=3:
            self.active=True
        self.quiet=0 if vote else self.quiet+1
        if self.quiet>=3: self.active=False
        alarm=bool(hard or spike or self.active)
        # Notifications are rising events, with cooldown for advisory repetition.
        # A new hard condition bypasses cooldown; the caller passes a hard level.
        previous_hard=getattr(self,'previous_hard',False)
        previous_alarm=getattr(self,'previous_alarm',False)
        notice=bool((hard and not previous_hard) or
                    (alarm and not previous_alarm and self.since_notice>=self.cooldown))
        if notice: self.since_notice=0
        self.previous_hard=bool(hard)
        self.previous_alarm=alarm
        return alarm,notice


def managed_predictions(model, y, temp, command, current, forest_scores, forest_threshold, cusum_threshold, raw_y=None):
    monitor=DiagnosticMonitor()
    alarm=ManagedAlarm(cusum_threshold)
    rules=[]; predictions=[]; notices=[]; crossings=[]
    z=model.innovations(y,temp,command)
    pos=neg=0.
    for k,value in enumerate(z):
        rule=bool(monitor.update(y[k] if raw_y is None else raw_y[k],command[k],current[k]))
        rules.append(rule)
        pos=max(0.,pos+value-.5); neg=max(0.,neg-value-.5)
        cross=max(pos,neg)>cusum_threshold
        crossings.append(cross)
        if cross: pos=neg=0.
        pred,notice=alarm.update(value,forest_scores[k]>forest_threshold,rule)
        predictions.append(pred); notices.append(notice)
    return np.asarray(predictions),np.asarray(notices),np.asarray(crossings)
