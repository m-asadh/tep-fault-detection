# Fault Detection on the Tennessee Eastman Process (PCA T²/SPE + Random Forest)

**Author:** Mohammed Asadh, B.Tech in Cyber Physical Systems, Government Engineering College Thrissur.

A two-stage fault-monitoring pipeline for the Tennessee Eastman Process (TEP), a standard simulated chemical plant with 52 sensor/actuator variables and 20 fault types:

1. **Detect:** raise an alarm when the plant leaves normal operation (PCA with Hotelling's T² and SPE statistics).
2. **Diagnose:** name the fault with a Random Forest classifier, run only after an alarm is confirmed.

**Results at a glance**
- 17 of 20 faults are detected. Faults 1, 4, 6, 7 and 14 are confirmed within about 3–5 readings (9–15 minutes), with near-zero false alarms before onset.
- Faults 3, 9 and 15 are statistically indistinguishable from normal operation for this method (tested, not assumed; see below).
- Fault naming: 79.6% window accuracy over all 21 classes (normal + 20 faults), 92.5% on the 17 detectable faults, and 99.4% of normal windows correctly called normal.

![T² and SPE for a detectable fault (1) and an undetectable one (9)](figures/t2_spe_fault1_vs_fault9.png)

The PCA monitoring framework follows the multivariate statistical process monitoring approach reviewed in Venkatasubramanian, Rengaswamy, Yin and Kavuri (2003), *Computers & Chemical Engineering*, Part III. This project implements and evaluates that framework. It does not claim to invent it.

## Data

Rieth et al. (2017), "Additional Tennessee Eastman Process Simulation Data for Anomaly Detection Evaluation", Harvard Dataverse, DOI [10.7910/DVN/6C3JR1](https://doi.org/10.7910/DVN/6C3JR1). The simulator is described in Downs and Vogel (1993).

Each run has 52 variables sampled every 3 minutes. Training runs have 500 readings with the fault starting after reading 20. Testing runs have 960 readings with the fault starting after reading 160. Each file holds 500 runs per fault and 500 fault-free runs. The data is not included in this repository: download the four `.RData` files into `DATA/`.

## Method

- **Normal model:** standardise the 52 variables using fault-free training data, then fit PCA. Keep the fewest components explaining at least 90% of normal variance (31 components).
- **T²:** sum over the 31 components of score² / component variance. Limit: chi-square, 31 degrees of freedom, α = 0.01 (limit 52.19).
- **SPE:** squared reconstruction error from the 31 components. Limit: Box's scaled chi-square approximation from the variance of the 21 discarded components, α = 0.01 (limit 11.79).
- **Alarm rule:** a reading is flagged if T² or SPE exceeds its limit. An alarm is confirmed after 3 consecutive flagged readings.
- **Detectability test:** a fault counts as detectable only if its test runs contain a confirmed alarm more often than fault-free test runs do (one-sided Fisher exact test, p < 0.01).
- **Classifier:** 200-tree Random Forest on non-overlapping 20-reading windows (per-variable mean and standard deviation, 104 features). Trained on fault-free runs 1–500 and faulty runs 1–50 per fault from the training files; tested on runs 1–50 of the testing files. Training and testing files are separate simulations, so no run appears in both.

## Results

### Detection (3-in-a-row rule, 500 test runs per fault)

*False alarms* are measured on readings before the fault starts (1–160). *Missed %* is the share of post-onset readings without a confirmed alarm. *Delay* is the number of readings from fault onset to the first confirmed alarm, averaged over runs where one occurred (1 reading = 3 minutes).

| Fault | Missed % | Delay | | Fault | Missed % | Delay |
|---|---|---|---|---|---|---|
| 1 | 0.5 | 5.0 | | 11 | 35.0 | 10.9 |
| 2 | 1.6 | 13.4 | | 12 | 2.0 | 10.7 |
| 3 | 99.9 | n/a | | 13 | 5.7 | 43.8 |
| 4 | 0.3 | 3.4 | | 14 | 0.3 | 3.3 |
| 5 | 77.5 | 3.2 | | 15 | 99.9 | n/a |
| 6 | 0.2 | 3.0 | | 16 | 84.0 | 44.5 |
| 7 | 0.2 | 3.0 | | 17 | 10.4 | 35.3 |
| 8 | 3.1 | 22.1 | | 18 | 6.6 | 53.0 |
| 9 | 99.9 | n/a | | 19 | 98.1 | 89.4 |
| 10 | 69.6 | 62.7 | | 20 | 53.3 | 46.4 |

![Readings missed per fault](figures/missed_by_fault.png)

The pre-onset false-alarm rate rounds to 0.0% for every fault with the 3-in-a-row rule, against 1.5% with a single-reading rule. Full tables: `results/evaluate.csv`.

**Faults 3, 9 and 15 are not detectable by this method.** On fault-free test runs, 28.8% of runs contain a confirmed alarm somewhere in readings 161–960. Faults 3, 9 and 15 reach 30.0%, 30.0% and 32.2%, which the Fisher test cannot separate from normal. Their delays would only measure chance alarms, so they are not reported. Fault 19 is weak but real: 1.9% of its readings are flagged against 0.07% in normal runs, and every run raises an alarm.

### Fault classification

| Measure | Value |
|---|---|
| Window accuracy, all 21 classes | 79.6% |
| Window accuracy, 17 detectable faults | 92.5% |
| Normal windows called normal | 99.4% |
| Faults 3, 9, 15 recall | 0% (all classified as normal) |

![Confusion matrix](figures/confusion_matrix.png)

Some faults that PCA mostly misses (5, 11, 19) are classified at about 99%. The classifier is trained on labelled faults and PCA is not, so this is not a like-for-like comparison: PCA can flag faults it has never seen, the classifier cannot.

### Streaming demo

`stream_demo.py` replays single test runs one reading at a time. Fault 1 was confirmed 5 readings after onset and named correctly 17 readings later. Fault 4 was confirmed after 3 readings and named correctly. Fault 9 raised no alarm. Naming a fault takes about 17 further readings (about 51 minutes) because the classifier needs a full 20-reading window.

## Limitations

- Three of the 20 faults (3, 9, 15) are indistinguishable from normal operation for this method.
- The alarm limits assume independent, roughly Gaussian readings, which TEP does not strictly satisfy. The measured false-alarm rate on fault-free test data (about 1% per statistic) is in line with the target anyway.
- The 3-reading confirmation rule trades about 2 extra readings of delay for near-zero false alarms.
- The classifier uses 50 runs per fault, not 500, a single train/test split and one random seed, with no hyperparameter tuning.
- No dynamic or deep-learning comparison is included yet.

## Repository layout

| File | Purpose |
|---|---|
| `tep_monitor.py` | Shared code: data loading, PCA monitor with T²/SPE limits, alarm rule, classifier features |
| `convert_data.py` | Convert the `.RData` files to parquet (run once) |
| `check_data.py`, `check_faults.py` | Data checks and a first look at which sensors each fault moves |
| `fit_pca.py` | Explained variance and number of components |
| `limits.py` | T²/SPE limits and false-alarm check on fault-free test data |
| `evaluate.py` | Detection results for all 20 faults |
| `classify.py` | Random Forest fault classification |
| `stream_demo.py` | One-reading-at-a-time replay of detection plus diagnosis |
| `make_figures.py` | Figures in `figures/` |
| `run_all.py` | Runs every step in order and saves outputs to `results/` |

## Reproduce

Python 3.11 or newer.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
python convert_data.py          # once, after placing the .RData files in DATA/
python run_all.py
```

## References

- Downs, J. J. and Vogel, E. F. (1993). A plant-wide industrial process control problem. *Computers & Chemical Engineering*, 17(3), 245–255.
- Rieth, C. A., Amsel, B. D., Tran, R. and Cook, M. B. (2017). Additional Tennessee Eastman Process Simulation Data for Anomaly Detection Evaluation. Harvard Dataverse.
- Venkatasubramanian, V., Rengaswamy, R., Yin, K. and Kavuri, S. N. (2003). A review of process fault detection and diagnosis, Part III: Process history based methods. *Computers & Chemical Engineering*, 27(3), 327–346.

## License

MIT. See `LICENSE`.
