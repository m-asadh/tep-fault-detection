"""Step 4: name the fault with a Random Forest on 20-reading windows.

Run evaluate.py first: the faults it marks as undetectable are reported separately.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix

from tep_monitor import RESULTS, testing_windows, train_forest, training_windows

Xtrain, ytrain = training_windows(normal_runs=500, fault_runs=50)
Xtest, ytest = testing_windows(runs=50)
print("Training windows:", Xtrain.shape)
print("Testing windows: ", Xtest.shape)

pred = train_forest(Xtrain, ytrain).predict(Xtest)

evaluation = pd.read_csv(RESULTS / "evaluate.csv")
hidden = evaluation.loc[~evaluation["detectable"], "fault"].tolist()
is_fault = ytest > 0
shown = is_fault & ~np.isin(ytest, hidden)

print(f"Accuracy, all 21 classes (normal + 20 faults): {accuracy_score(ytest, pred) * 100:.1f}%")
print(f"Accuracy, the {20 - len(hidden)} detectable faults (excluding {hidden}): "
      f"{(pred[shown] == ytest[shown]).mean() * 100:.1f}%")
print(f"Normal windows called normal:    {(pred[~is_fault] == 0).mean() * 100:.1f}%")
print(f"Faulty windows called any fault: {(pred[is_fault] > 0).mean() * 100:.1f}%")

labels = list(range(21))
cm = confusion_matrix(ytest, pred, labels=labels)
wrong = cm.copy()
np.fill_diagonal(wrong, 0)
table = pd.DataFrame({"class": labels,
                      "correct_%": (cm.diagonal() / cm.sum(axis=1) * 100).round(1),
                      "most_confused_with": wrong.argmax(axis=1)})
print(table.to_string(index=False))

block = [0] + hidden
print("Look-alike block (rows = truth, columns = prediction):")
print(pd.DataFrame(cm[np.ix_(block, block)], index=block, columns=block))

RESULTS.mkdir(exist_ok=True)
table.to_csv(RESULTS / "classify.csv", index=False)
pd.DataFrame(cm, index=labels, columns=labels).to_csv(RESULTS / "confusion_matrix.csv")
