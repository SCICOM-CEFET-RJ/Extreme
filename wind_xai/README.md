# Explainable wind turbine failure forecasts

This exploratory benchmark predicts **any recorded component failure** within 7, 30 or 60 days. It combines the original daily benchmark and the history/fleet ablation. These are reference models for future extreme-value experiments. Neither GPD nor GEV is used here.

## Reproduce locally

Use Python 3.12. From this directory run

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python run.py /path/to/prepared/data local_results
```

The prepared folder must contain scada.parquet and falhas.csv. To prepare them, obtain authorized copies of the wind challenge archives. Place wind-farm-training-testing.zip (signals and metmast training/testing CSVs) and wind-farm-year.zip (htw-failures-2016.csv and htw-failures-2017.csv) in one directory. Run the following from wind_xai with absolute paths. Use a fresh private output directory.

```bash
mkdir /path/to/prepared
(cd /path/to/prepared && python /path/to/Extreme/wind_xai/rebuild.py /path/to/archives)
```

The archive CSVs use semicolons and UTC timestamps. The builder joins meteorology by exact timestamp and quarantines all rows with ambiguous turbine/time keys. Missing measurements remain missing. The reference data have 521,664 retained readings, five turbines and 28 events. The optional rotulos.parquet labels each component over [t,t+60 days), keeping incomplete negatives unknown. The forecasting experiment instead reconstructs strictly future labels from the event log.

## Design

- Each UTC midnight uses the previous day with at least 108 readings. Features include four mean temperatures relative to ambient (generator bearing, gearbox oil, hydraulic oil and transformer phase 1), active power and wind speed.
- History adds the trailing mean over up to seven available days per turbine and deviation from that mean. Fleet adds deviation from the same-day median across available turbines including itself and its trailing mean. Combined uses all 30 inputs.
- A positive label means a failure on that turbine in (t,t+h]. Training horizons end before January 2017. Testing uses complete windows in 2017 on the same machines. Scaling uses training data only.
- The frequency baseline uses training prevalence by turbine. LR is logistic regression. RF is a random forest. [Metrics](results/metrics.csv) include average precision and ROC AUC for 24 configurations and three baseline rows.
- [Mean absolute Shapley values](results/importance.csv) use log-odds for LR and score units for RF. For RF, all coalitions of six original inputs or three combined groups are enumerated over 16 sampled training rows. No RF explanations are provided for the two intermediate ablations. Additivity is checked for each explained prediction.

## Interpretation

At 30 days the combined forest reached 0.7145 ROC AUC and 0.3555 AP versus 0.6821 and 0.3169 with daily inputs. At 60 days the combined forest performed worse than the original forest. The same test year informed comparisons. With 12 recorded events in 2017 and overlapping windows, these results require independent validation. Explanations describe model behavior and cannot establish fault causes. Never use these scores directly as maintenance thresholds.

Keep input files, event logs and per-observation outputs private. Only aggregate metrics and importances are included here.
