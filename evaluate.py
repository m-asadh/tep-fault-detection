"""Step 3: detection performance on all 20 faults with the 3-in-a-row alarm rule.

A fault counts as detectable only if its test runs raise confirmed alarms
more often than fault-free runs do (one-sided Fisher exact test, p < 0.01).
"""
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

from tep_monitor import CONFIRM, FAULTS, RESULTS, TEST_ONSET, PCAMonitor, by_run, confirm, load

monitor = PCAMonitor().fit(load("FaultFree_Training"))


def alarms(df):
    raw = by_run(monitor.flags(df), df)
    return raw, confirm(raw)


# Baseline: confirmed alarms on fault-free test runs over the same readings
normal = load("FaultFree_Testing")
_, normal_alarm = alarms(normal)
normal_after = normal_alarm[:, TEST_ONSET:]
normal_hit = normal_after.any(axis=1)
print(f"Fault-free runs: {normal_after.mean() * 100:.3f}% of readings after {TEST_ONSET} flagged, "
      f"{normal_hit.mean() * 100:.1f}% of runs contain a confirmed alarm")

rows = []
for f in FAULTS:
    d = load("Faulty_Testing", [("faultNumber", "==", f)])
    raw, alarm = alarms(d)
    before, after = alarm[:, :TEST_ONSET], alarm[:, TEST_ONSET:]
    hit = after.any(axis=1)

    _, p = fisher_exact([[hit.sum(), (~hit).sum()],
                         [normal_hit.sum(), (~normal_hit).sum()]], alternative="greater")
    detectable = bool(p < 0.01)
    delay = after.argmax(axis=1)[hit] + 1

    rows.append({"fault": f,
                 "false_alarm_%": before.mean() * 100,
                 "false_alarm_single_%": raw[:, :TEST_ONSET].mean() * 100,
                 "missed_%": (1 - after.mean()) * 100,
                 "delay_readings": delay.mean() if detectable and hit.any() else np.nan,
                 "runs_alarmed_%": hit.mean() * 100,
                 "p_vs_normal": p,
                 "detectable": detectable})

table = pd.DataFrame(rows).round({"false_alarm_%": 1, "false_alarm_single_%": 1, "missed_%": 1,
                                  "delay_readings": 1, "runs_alarmed_%": 1, "p_vs_normal": 4})
print(f"\nAlarm rule: {CONFIRM} consecutive flagged readings. Delay in readings (1 reading = 3 min).")
print(table.to_string(index=False, na_rep="n/a"))
print(f"\nMean pre-onset false alarms: {table['false_alarm_%'].mean():.1f}% with the {CONFIRM}-in-a-row rule, "
      f"{table['false_alarm_single_%'].mean():.1f}% with a single-reading rule")
print("Not distinguishable from normal operation:", table.loc[~table["detectable"], "fault"].tolist())

RESULTS.mkdir(exist_ok=True)
table.to_csv(RESULTS / "evaluate.csv", index=False)
