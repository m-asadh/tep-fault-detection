"""Step 6: draw the README figures into figures/. Run after evaluate.py and classify.py."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tep_monitor import FIGURES, RESULTS, TEST_ONSET, PCAMonitor, load

FIGURES.mkdir(exist_ok=True)
monitor = PCAMonitor().fit(load("FaultFree_Training"))

# 1. T² and SPE over one test run: a detectable fault (1) next to an undetectable one (9)
fig, axes = plt.subplots(2, 2, figsize=(11, 6), sharex=True)
for col, fault in enumerate([1, 9]):
    run = load("Faulty_Testing", [("faultNumber", "==", fault), ("simulationRun", "==", 1)])
    t2, spe = monitor.statistics(run)
    hours = np.arange(1, len(run) + 1) * 3 / 60
    for row, (values, limit, name) in enumerate([(t2, monitor.t2_limit, "T²"),
                                                 (spe, monitor.spe_limit, "SPE")]):
        ax = axes[row, col]
        ax.plot(hours, values, lw=0.8)
        ax.axhline(limit, color="red", ls="--", lw=1)
        ax.axvline(TEST_ONSET * 3 / 60, color="black", ls=":", lw=1)
        ax.set_yscale("log")
        ax.set_ylabel(name)
        if row == 0:
            ax.set_title(f"Fault {fault}, test run 1")
        else:
            ax.set_xlabel("hours")
fig.legend([axes[0, 0].lines[1], axes[0, 0].lines[2]], ["alarm limit (99%)", "fault starts"],
           loc="lower center", ncol=2, frameon=False)
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(FIGURES / "t2_spe_fault1_vs_fault9.png", dpi=150)
plt.close(fig)

# 2. Share of post-onset readings missed, per fault
ev = pd.read_csv(RESULTS / "evaluate.csv")
fig, ax = plt.subplots(figsize=(10, 3.8))
colors = np.where(ev["detectable"], "tab:blue", "lightgray")
ax.bar(ev["fault"].astype(str), ev["missed_%"], color=colors)
ax.set_xlabel("fault")
ax.set_ylabel("readings missed (%)")
ax.set_title("PCA T²/SPE detection, 3-in-a-row rule (gray = indistinguishable from normal)")
ax.set_ylim(0, 100)
fig.tight_layout()
fig.savefig(FIGURES / "missed_by_fault.png", dpi=150)
plt.close(fig)

# 3. Random Forest confusion matrix, as % of each true class
cm = pd.read_csv(RESULTS / "confusion_matrix.csv", index_col=0).values
pct = cm / cm.sum(axis=1, keepdims=True) * 100
fig, ax = plt.subplots(figsize=(8, 7))
im = ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
ax.set_xticks(range(21))
ax.set_yticks(range(21))
ax.set_xlabel("predicted class (0 = normal)")
ax.set_ylabel("true class (0 = normal)")
ax.set_title("Random Forest fault classification (% of each true class)")
fig.colorbar(im, ax=ax, fraction=0.046)
fig.tight_layout()
fig.savefig(FIGURES / "confusion_matrix.png", dpi=150)
plt.close(fig)

print("Saved 3 figures to", FIGURES)
