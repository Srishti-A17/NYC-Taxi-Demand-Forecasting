# NYC Taxi Demand Forecasting
### When the Subway Fails, Who Rides?

**NYU CUSP | Machine Learning for Cities (CUSP-GX 7033) | Spring 2026**

**Team:** Srishti Ananya · Yiling Xu · Yuan Zou · Hao Wang

---

## Overview

This project investigates whether New York City subway disruptions cause measurable increases in yellow taxi demand, and if so, which zones and hours are most affected. Using 2024 data from three sources — NYC Yellow Taxi trip records, MTA subway ridership, and MTA service alerts — we build an end-to-end machine learning pipeline that forecasts taxi demand at zone-hour resolution and detects anomalies linked to transit disruptions.

The key novel contribution is a **dynamic zone-specific, hour-specific disruption flag** that links MTA service alerts directly to the taxi zones they actually affect — unlike prior work that uses city-wide disruption signals.

---

## Research Question

> When the MTA reports a service disruption, does yellow taxi demand increase in zones that have subway access, compared to zones without subway access and compared to non-disrupted hours?

---

## Project Structure

```
nyc-taxi-demand-forecasting/
│
├── data/
│   ├── raw/                          # Raw parquet, CSV files (not tracked)
│   └── processed/
│       ├── taxi_2024_hourly_zone.csv
│       ├── subway_station_hourly_2024.csv
│       ├── subway_zone_hourly_2024.csv
│       └── final_zone_dataset_2024.csv
│
├── notebooks/
│   └── ML_Final_code.ipynb           # Main project notebook
│
├── figures/                          # All plots generated in the analysis
│
├── ML_Project_Report.pdf             # Final project report
├── ML_Project_Presentation.pptx      # Presentation slides
└── README.md
```

---

## Data Sources

| Dataset | Source | Link |
|---|---|---|
| NYC Yellow Taxi trips (2024) | NYC TLC | [TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) |
| MTA Subway hourly ridership | NY Open Data | [MTA Subway Hourly Ridership 2020–2024](https://data.ny.gov/Transportation/MTA-Subway-Hourly-Ridership-2020-2024/wujg-7c2s/about_data) |
| MTA Service Alerts | NY Open Data | [MTA Service Alerts Beginning April 2020](https://data.ny.gov/Transportation/MTA-Service-Alerts-Beginning-April-2020/7kct-peq7/about_data) |
| MTA Subway Stations | NY Open Data | [MTA Subway Stations Map](https://data.ny.gov/Transportation/MTA-Subway-Stations-Map/p6ps-59h2) |
| NYC Taxi Zone Shapefile | NYC TLC | [Taxi Zone Shapefile](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) |

---

## Methodology

### Part 1 — Data Pipeline (Yiling Xu)

- Loaded 12 monthly parquet files of NYC yellow taxi trips
- Aggregated trip counts to **hourly zone-level** using `tpep_pickup_datetime` floored to hour and `PULocationID`
- Processed MTA subway ridership at station-complex level to hourly resolution
- Performed **spatial join** using GeoPandas to map subway stations to NYC taxi zones via the taxi zone shapefile
- Aggregated station-level ridership to zone-level
- Fixed timestamp parsing issues and standardized all datasets to a common hourly resolution
- Final merged dataset: `hour | zone | taxi_count | ridership`

**Output:** `final_zone_dataset_2024.csv` — 1,062,021 rows, one row per taxi zone per hour across all of 2024

---

### Part 2 — Feature Engineering (Srishti Ananya)

Built 17 features across four groups from the merged base dataset:

#### Temporal Features
| Feature | Values | Description |
|---|---|---|
| `hour_of_day` | 0–23 | Within-day demand cycle |
| `day_of_week` | 0–6 | Weekly demand cycle (0=Monday) |
| `month` | 1–12 | Seasonal variation |
| `is_weekend` | 0 or 1 | 1 if Saturday or Sunday |
| `is_rush_hour` | 0 or 1 | 1 if hour in {7,8,9,17,18,19} |

#### Spatial Features
| Feature | Values | Description |
|---|---|---|
| `zone_mean_demand` | float | Average hourly pickups per zone across full year |
| `n_subway_stations` | int | Number of subway station complexes per zone |
| `has_subway` | 0 or 1 | 1 if zone has at least one subway station |

#### Lag and Rolling Features
| Feature | Description |
|---|---|
| `taxi_lag_1h` | Demand in the previous hour (strongest single predictor) |
| `taxi_lag_24h` | Demand at same hour yesterday |
| `taxi_roll_3h` | 3-hour rolling mean of previous hours (smoothed short-term trend) |
| `taxi_roll_24h` | 24-hour rolling mean of previous hours (smoothed daily trend) |

#### Disruption Flag (Novel Contribution)
| Feature | Values | Description |
|---|---|---|
| `disruption` | 0 or 1 | 1 if MTA alert active that hour AND zone has subway access |

The disruption flag is constructed as:
```python
final_zone_df['disruption'] = (
    final_zone_df['hour'].isin(disrupted_hours) &
    final_zone_df['zone'].isin(subway_zones)
).astype(int)
```

This makes it **zone-specific and hour-specific** — unlike city-wide disruption signals used in prior literature.

> **Key fix:** MTA alerts timestamps were parsing as 1970-01-01 due to an AM/PM format mismatch. Fixed by re-parsing with `format='%m/%d/%Y %I:%M:%S %p'`.

#### Key observations during feature engineering
- Evening rush peaks at 6–8pm; morning secondary peak at 7–9am; lowest demand at 3–5am
- Friday and Saturday are peak taxi demand days; Monday and Tuesday are lowest
- March–May and September–November have higher demand than July–August
- Disrupted hours show **consistently higher taxi demand across all hours of the day** — not just rush hour
- 1-hour lag is nearly linearly correlated with current demand confirming strong autocorrelation

---

### Part 3 — Train/Test Split (Srishti Ananya)

Two strategies were evaluated:

| Strategy | y_train mean | y_test mean | Decision |
|---|---|---|---|
| Chronological 80/20 | -6.16 | +24.65 | ❌ Seasonal bias (Nov/Dec in test) |
| Random 80/20 (seed=42) | ~0.00 | ~0.00 | ✅ Used |

The chronological split concentrated November and December 2024 (high holiday demand) entirely in the test set, introducing systematic seasonal bias. The random split draws evenly across all twelve months, ensuring balanced train and test distributions.

```python
from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
```

---

### Part 4 — GP Regression and Anomaly Detection (Yuan Zou)

- Fitted a **Gaussian Process Regression** model on a 5,000-row sample (GP scales as O(n³); full dataset infeasible)
- Kernel: `ConstantKernel × RBF + WhiteKernel`
- All 13 features standardized with `StandardScaler` before fitting
- Target `taxi_count` centered by subtracting mean before fitting
- Anomaly detection: residuals converted to z-scores; observations with `residual_z > 2` flagged as anomalies

**Results:**

| Metric | Value |
|---|---|
| MAE | 11.53 |
| RMSE | 29.76 |
| R² | 0.851 |
| Mean residual (no disruption) | 1.995 |
| Mean residual (disruption) | 4.221 |
| Anomaly rate (no disruption) | 2.26% |
| Anomaly rate (disruption) | 3.40% |

Disruption periods show **~50% higher anomaly rate** and **2× higher mean residual**, consistent with a subway-to-taxi substitution effect.

---

### Part 5 — Bayesian Network and DBSCAN (Hao Wang)

#### Bayesian Network
- Fixed structure: `subway_drop, rush, wknd, zone_group → taxi_anom`
- `subway_drop`: proxy variable — 1 if zone has subway AND ridership dropped more than 1.5 standard deviations below baseline
- Used add-one (Laplace) smoothing for small cells
- High-demand zones (airports, Midtown) show highest anomaly probability regardless of disruption
- Simple ridership-drop proxy did not show a clear positive relationship with taxi anomalies in the GP test sample

#### DBSCAN Zone-Level Outlier Detection
- Feature-space clustering using zone-level summaries: `mean_taxi`, `q95_taxi`, `anom_rate`, `combo_rate`, `mean_rider`
- Zones labeled `-1` are structural outliers — unlike all other zones in feature space
- Top outlier zones by anomaly rate: East Village, Midtown Center, Lincoln Square East, Midtown North, Times Sq/Theatre District
- Top outlier zones by mean demand: JFK Airport, Times Sq/Theatre District, Midtown North

---

## Key Findings

1. Subway disruptions are associated with **consistently higher taxi demand across all hours of the day**, not just rush hour
2. The GP model achieves **R² = 0.851**, confirming that temporal, spatial, and lag features explain most normal demand variation
3. Disruption hours show **mean residual of 4.221** vs **1.995** for non-disruption hours — taxi demand significantly exceeds the expected baseline during disruptions
4. Anomaly rate rises from **2.26% to 3.40%** during disruptions — a ~50% relative increase
5. Zone type (high vs low demand) is a stronger predictor of anomaly concentration than the disruption proxy alone
6. Anomalous zones are concentrated in Manhattan hubs: Midtown, Times Square, Penn Station, Upper East Side

---

## Limitations

- The disruption flag is a proxy — it captures whether an alert was active but not the severity, line-specific nature, or exact duration of the disruption
- Analysis is correlational, not causal — weather, events, and traffic may also influence both subway ridership and taxi demand simultaneously
- GP regression was trained on a 5,000-row sample due to computational constraints; results may not fully generalize to all 1,062,021 zone-hours
- Using 13 features in GP is unconventional; dimensionality reduction (e.g., PCA) before fitting is a natural next step
- Bayesian network dependency analysis was conducted on the GP test sample (~1,000 records); results are exploratory
- Green taxis, Uber, and Lyft are not included — ride-hailing may absorb a larger share of displaced subway riders

---

## Team Contributions

| Team Member | Component |
|---|---|
| **Yiling Xu** | Data pipeline: raw taxi parquet ingestion, hourly zone aggregation, MTA ridership processing, spatial join of stations to zones |
| **Srishti Ananya** | Feature engineering: temporal, spatial, lag, and rolling features; MTA timestamp bug fix; zone-aware disruption flag construction; train/test split design and seasonal bias analysis; all visualizations in this section |
| **Yuan Zou** | GP regression: model fitting on feature matrix, residual-based anomaly detection, disruption residual comparison |
| **Hao Wang** | Bayesian network: conditional probability table with Laplace smoothing; DBSCAN zone-level outlier detection |

---

## References

1. MTA (2024). *Subway and Bus Ridership for 2024*. Metropolitan Transportation Authority. https://www.mta.info/agency/new-york-city-transit/subway-bus-ridership-2024

2. Yao, H., Wu, F., Ke, J., Tang, X., Jia, Y., Lu, S., Gong, P., Ye, J., and Li, Z. (2018). Deep Multi-View Spatial-Temporal Network for Taxi Demand Prediction. *Proceedings of the AAAI Conference on Artificial Intelligence*, 32(1). https://ojs.aaai.org/index.php/AAAI/article/view/11836

3. Zhao, K., Khryashchev, D., and Vo, H. (2021). Predicting Taxi and Uber Demand in Cities: Approaching the Limit of Predictability. *IEEE Transactions on Knowledge and Data Engineering*, 33(6), 2723–2736. https://ieeexplore.ieee.org/document/8929011

4. Safikhani, A., Kamga, C., Mudigonda, S., Faghih, S.S., and Moghimi, B. (2020). Spatio-temporal modeling of yellow taxi demands in New York City using generalized STAR models. *International Journal of Forecasting*, 36(3), 1138–1148. https://www.sciencedirect.com/science/article/abs/pii/S0169207018301468

5. Pham, K.H., Ipeirotis, P.G., and Sundararajan, A. (2019). Ridesharing and the Use of Public Transportation. *Proceedings of the International Conference on Information Systems (ICIS 2019)*. https://katherinehoffmannpham.com/pdfs/icis_2019.pdf

6. Borowski, T. et al. (2023). Does ridesourcing respond to unplanned rail disruptions? A natural experiment analysis of mobility resilience and disparity. *Cities*, Elsevier. https://www.sciencedirect.com/science/article/abs/pii/S0264275123002512

7. GPLab_with_Answers.ipynb. Machine Learning for Cities, CUSP-GX 7033, NYU, Spring 2026.

8. AnomalyDetectionPracticeSolution.ipynb. Machine Learning for Cities, CUSP-GX 7033, NYU, Spring 2026.

---

## Requirements

```
pandas
numpy
geopandas
scikit-learn
matplotlib
pyarrow
pgmpy
```

Install all dependencies:
```bash
pip install pandas numpy geopandas scikit-learn matplotlib pyarrow pgmpy
```

---

*NYU Center for Urban Science and Progress (CUSP) | Machine Learning for Cities CUSP-GX 7033 | Spring 2026*
