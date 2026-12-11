"""Step 2: set the T² and SPE alarm limits and check them on unseen fault-free data."""
from tep_monitor import PCAMonitor, load

normal = load("FaultFree_Training")
monitor = PCAMonitor().fit(normal)
print(f"Components kept: {monitor.k}")
print(f"T2 limit:  {monitor.t2_limit:.2f}")
print(f"SPE limit: {monitor.spe_limit:.2f}")

# Sanity check on the training data: average T2 should be close to k,
# average SPE close to the total variance of the discarded components.
t2, spe = monitor.statistics(normal)
print(f"Average T2 on training data:  {t2.mean():.2f} (expected about {monitor.k})")
print(f"Average SPE on training data: {spe.mean():.2f} (expected about {monitor.dropped.sum():.2f})")

# False-alarm rate on fault-free test runs, single-reading rule
t2, spe = monitor.statistics(load("FaultFree_Testing"))
print(f"False alarms, T2 alone:  {(t2 > monitor.t2_limit).mean() * 100:.2f}%")
print(f"False alarms, SPE alone: {(spe > monitor.spe_limit).mean() * 100:.2f}%")
print(f"False alarms, either:    {((t2 > monitor.t2_limit) | (spe > monitor.spe_limit)).mean() * 100:.2f}%")
