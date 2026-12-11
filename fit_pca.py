"""Step 1: fit PCA on fault-free training data and choose how many components to keep."""
import numpy as np

from tep_monitor import VARIANCE_TARGET, PCAMonitor, load

monitor = PCAMonitor().fit(load("FaultFree_Training"))
cumulative = np.cumsum(monitor.pca.explained_variance_ratio_)

for k in [5, 10, 15, 20, 25, 30, 35, 40]:
    print(f"{k:>2} components explain {cumulative[k - 1] * 100:.1f}% of normal variance")
print(f"Kept {monitor.k} components: the fewest reaching {VARIANCE_TARGET:.0%}")
