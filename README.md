# Fleet Safety & Risk Analytics

**Big data pipeline + BI dashboard + machine learning on truck-fleet telematics data**

![Power BI dashboard](images/dashboard.png)

Fleet managers need a consistent way to decide which drivers to review first and to turn raw telematics records into targeted coaching. This project builds an end-to-end pipeline. Raw CSV files go into a Hadoop cluster, a risk score is computed for every driver, and the results feed an interactive Power BI dashboard and Python models that predict abnormal driving events and group drivers into behavioral profiles.

> Group project for **BUAN 6346 / MIS 6346 – Big Data** (Fall 2026), The University of Texas at Dallas.

---

## Tech stack

| Layer | Tools |
|---|---|
| Storage & processing | Hadoop HDFS, Apache Hive, Apache Pig, Impala (Cloudera VM) |
| Data transfer | SCP from Windows to the Cloudera VM |
| BI & visualization | Power BI (data model, DAX measures, map, tooltips) |
| Machine learning | Python, pandas, scikit-learn, matplotlib, seaborn |

## Data pipeline

```
5 CSV source files ──SCP──▶ HDFS + Hive (8 tables) ──▶ Apache Pig (risk factor per driver)
                                     │                               │
                                     ▼                               ▼
                             Impala (SQL serving) ───────▶ Power BI dashboard
                                     │                               ▲
                                     ▼                               │
                     Hive/Pig exports ──▶ Python models ──▶ driver-profile CSV
```

**Dataset:** 25 drivers, 20 trucks, 8,000 telematics readings (91 abnormal), and monthly mileage from January 2009 to June 2013.

**Risk factor** = abnormal events ÷ total miles × 1,000,000. Drivers with a risk factor of **7.0 or higher** go to management review.

![ERD](images/erd.png)

---

## Business questions & key findings

| # | Question | Finding |
|---|---|---|
| 1 | Which drivers should be reviewed first? | **7 of 25 drivers (28%)** meet the 7.0 alert threshold. Driver A97 is highest, with a risk factor of 31.4 (17 events over 540,949 miles). |
| 2 | Which cities have the highest abnormal-event rates? | **Reno** has the highest rate per record (6 events in 211 records). Stockton has the most events in total. |
| 3 | Which unsafe behavior is most common for each truck model? | **Unsafe tail distance** leads for Caterpillar (13 of 19 events) and Ford (9 of 18). **Overspeed** leads for Peterbilt. |
| 4 | When did fleet fuel efficiency decline? | The three largest monthly MPG drops also had lower total mileage. This is a correlation, not a proven cause. |
| 5 | Can we predict abnormal readings and profile drivers? | Logistic regression ranks abnormal readings better than random forest under driver-grouped cross-validation. K-Means separates an **Aggressive** profile of 5 drivers. |

### Q5: Machine learning details

- **Class imbalance:** only 1.14% of readings are abnormal, so the models are evaluated with **ROC-AUC and PR-AUC** instead of accuracy.
- **No leakage:** the evaluation uses **5-fold GroupKFold by driver**, so no driver appears in both training and test data. The label-equivalent field and the truck make (which acts as a driver proxy) are excluded.
- **Driver profiles:** K-Means (k = 3) on per-driver event rates, speed patterns and idling.

| Profile | Drivers | Mean risk factor |
|---|---|---|
| Safe | 12 | 3.24 |
| Moderate | 8 | 3.68 |
| Aggressive | 5 (A39, A50, A73, A88, A97) | 20.08 |

Frequent unsafe following and tail-distance events set the Aggressive group apart. Average speed is about the same in all three groups.

<p float="left">
  <img src="python/figures/q5_roc_pr.png" width="49%" />
  <img src="python/figures/q5_driver_clusters.png" width="49%" />
</p>

See [`python/README.md`](python/README.md) for the full modeling walkthrough.

---

## Recommendations

1. **Review the seven flagged drivers** (A97, A73, A39, A50, A88, A54, A20) with coaching specific to each event type.
2. **Focus monitoring on Reno, Stockton and Holtville**, and look at event counts and operating exposure together.
3. **Target coaching** using the truck-model behavior patterns and the driver profiles.
4. **Strengthen the next model** with time-stamped events and more drivers before using it in operations.

---

## Repository structure

```
├── hadoop/          Hive & Pig screenshots (table setup, sample query, risk-factor results)
├── powerbi/         ANT_Dashboard.pbix (open in Power BI Desktop)
├── python/          Q5 scripts, figures and result CSVs
├── images/          Dashboard and ERD images
└── presentation/    Final presentation (PDF)
```

## How to run

**Dashboard:** open `powerbi/ANT_Dashboard.pbix` in [Power BI Desktop](https://powerbi.microsoft.com/desktop/) (free).

**Python models:**
```bash
cd python
pip install -r ../requirements.txt
# place events_features.tsv and riskfactor.tsv (Hive/Pig exports) in this folder
python q5_01_explore.py
python q5_02_classifier.py
python q5_03_clusters.py
```

---

## Team (Group 7)

Raed Hussein Alfaify · Majed Almutiri · Ashish Balenahalli Ramesha · **Samarth Bhaskar** · Srujana Makarande

*The dataset is the trucking telematics sample data supplied for the course.*
