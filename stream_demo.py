"""Step 5: replay single test runs one reading at a time, as a live plant would see them.

PCA raises the alarm; once it is confirmed, the Random Forest names the fault
from the first full 20-reading window starting at the alarm.
"""
from tep_monitor import (CONFIRM, TEST_ONSET, WINDOW, PCAMonitor, load, train_forest,
                         training_windows, window_stats)

monitor = PCAMonitor().fit(load("FaultFree_Training"))
print("Training the forest, please wait...")
forest = train_forest(*training_windows(normal_runs=500, fault_runs=50))
print("Forest ready.")


def replay(title, name, fault, run, onset):
    filters = [("simulationRun", "==", run)]
    if fault > 0:
        filters.append(("faultNumber", "==", fault))
    rows = load(name, filters)[monitor.sensors].values

    print(f"\n===== {title} =====")
    streak, start, due = 0, None, None
    for i in range(1, len(rows) + 1):
        t2, spe = monitor.statistics(rows[i - 1:i])
        over = t2[0] > monitor.t2_limit or spe[0] > monitor.spe_limit
        streak = streak + 1 if over else 0

        if streak == CONFIRM and due is None:
            start = i - CONFIRM + 1
            due = start + WINDOW - 1
            if onset is None or i <= onset:
                kind = "FALSE ALARM (no fault has started)"
            else:
                kind = f"real fault caught, {i - onset} readings after it started"
            print(f"reading {i} (minute {3 * i}): ALARM confirmed - {kind}")

        if due is not None and i == due:
            window = rows[start - 1:start - 1 + WINDOW]
            guess = int(forest.predict(window_stats(window).reshape(1, -1))[0])
            answer = "normal (the forest cannot name a fault)" if guess == 0 else f"fault {guess}"
            truth = "no fault" if fault == 0 else f"fault {fault}"
            print(f"reading {i} (minute {3 * i}): forest says {answer}. True answer: {truth}")
            return

    if due is None:
        print("No alarm raised in", len(rows), "readings.")


replay("Normal run", "FaultFree_Testing", 0, 7, None)
for f in [1, 4, 9]:
    replay(f"Fault {f}", "Faulty_Testing", f, 7, TEST_ONSET)
