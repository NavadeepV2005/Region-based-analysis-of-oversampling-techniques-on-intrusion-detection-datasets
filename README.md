# Where Do Oversampling Methods Actually Help? A Region-Based Look at Intrusion Detection

This repo has the code, results and figures for our paper, **"Region-Based Analysis of Oversampling Techniques for Imbalanced Intrusion Detection Datasets."**

Network intrusion datasets are lopsided: there is far more normal traffic than attack traffic. People usually fix this with oversampling (SMOTE and its relatives) and then check whether overall accuracy or F1 went up. We thought that hides something important. Not every attack sample is equally hard to catch, and a method can look fine on average while still missing the attacks that matter most.

So we sorted the attack samples into three groups and looked at the errors in each one:

- **Safe**: clearly separated from normal traffic, easy to classify.
- **Danger**: sitting near the decision boundary, mixed in with normal traffic.
- **Noise**: buried deep inside normal traffic, behaving like outliers.

We then compared five oversampling methods on three well-known datasets to see which ones fix which kind of error.

## What we found

- Most missed attacks live in the Danger and Noise regions, not the Safe one.
- Every oversampling method cuts Danger-region errors. The biggest win was SMOTE-ENN on UNSW-NB15, which brought the Danger error rate from 17.09% down to 0.49%.
- Noise-region errors are less predictable. They depend a lot on the dataset and method. On UNSW-NB15, for example, SMOTE-ENN took Noise errors from 46.30% to 1.85%, but SMOTE and SMOTE-Tomek still left 22.22% and 16.67%. We think this is a sign that noise-aware resampling is worth building.
- Overall F1 barely changes between methods, so it can't tell you any of this. You only see it when you look region by region.

### Region error rates (%), averaged over three classifiers

| Dataset | Technique | F1 (%) | Recall (%) | Safe err | Danger err | Noise err |
|---|---|---|---|---|---|---|
| UNSW-NB15 | No Resampling | 96.42 | 97.90 | 0.10 | 17.09 | 46.30 |
| UNSW-NB15 | SMOTE | 96.08 | 99.02 | 0.05 | 7.91 | 22.22 |
| UNSW-NB15 | Borderline-SMOTE | 95.75 | 99.42 | 0.10 | 4.20 | 11.11 |
| UNSW-NB15 | ADASYN | 95.75 | 99.45 | 0.07 | 4.01 | 12.96 |
| UNSW-NB15 | SMOTE-Tomek | 96.12 | 99.10 | 0.03 | 7.54 | 16.67 |
| UNSW-NB15 | SMOTE-ENN | 95.55 | 99.90 | 0.04 | **0.49** | **1.85** |
| CIC-IDS2017 | No Resampling | 96.41 | 99.44 | 0.40 | 8.85 | 30.56 |
| CIC-IDS2017 | SMOTE | 96.96 | 99.50 | 0.38 | 7.08 | 19.44 |
| CIC-IDS2017 | Borderline-SMOTE | 95.62 | 99.09 | 0.91 | 0.29 | 5.56 |
| CIC-IDS2017 | ADASYN | 93.62 | 99.23 | 0.77 | **0.00** | 8.33 |
| CIC-IDS2017 | SMOTE-Tomek | 96.91 | 99.49 | 0.39 | 7.08 | 19.44 |
| CIC-IDS2017 | SMOTE-ENN | 96.84 | 99.50 | 0.38 | 7.67 | 5.56 |
| WUSTL-IIoT-2021 | No Resampling | 98.88 | 99.70 | 0.19 | 60.00 | 0.00 |
| WUSTL-IIoT-2021 | Borderline-SMOTE | 98.14 | 99.65 | 0.34 | **6.67** | 0.00 |
| WUSTL-IIoT-2021 | ADASYN | 98.03 | 99.60 | 0.39 | **6.67** | 0.00 |

The complete results for every dataset, technique and classifier are in [`region_analysis_v3/region_results_full.csv`](region_analysis_v3/region_results_full.csv).

> **A fair warning:** WUSTL-IIoT-2021 has only 5 Danger and 1 Noise test samples, so its percentages jump in big steps. Don't read too much into them.

## How it works

1. **Data.** Each dataset is sampled down to 200,000 rows and turned into a binary problem (normal vs attack), with an 80/20 stratified train/test split.
2. **Finding the regions.** For every attack sample we look at its *k* nearest neighbours (k = 5 by default, plus 10 and 15 to check the results hold up). All neighbours attack: Safe. A mix: Danger. All normal: Noise.
3. **Oversampling.** SMOTE, Borderline-SMOTE, ADASYN, SMOTE-Tomek and SMOTE-ENN, plus a no-resampling baseline. Resampling is applied to the training set only, so nothing leaks into the test set.
4. **Classifiers.** Random Forest, XGBoost and Logistic Regression.
5. **Metrics.** Recall, F1, MCC, and the region error rate (misclassified samples in a region divided by all samples in that region). We also ran Friedman and Wilcoxon signed-rank tests, with Bonferroni correction.
6. **Extras.** A k-sensitivity check, an ablation by region subset (Safe only, Safe+Danger, Danger only), and an analysis of where each method places its synthetic samples.

### The datasets

| Dataset | Samples used | Attacks | Normal | Imbalance | Features |
|---|---|---|---|---|---|
| WUSTL-IIoT-2021 | 200,000 | 14,579 | 185,421 | 12.72 : 1 | 43 |
| UNSW-NB15 | 200,000 | 25,297 | 174,703 | 6.91 : 1 | 39 |
| CIC-IDS2017 | 200,000 | 41,599 | 158,401 | 3.81 : 1 | 68 |

How the attack samples split into regions at k = 5:

| Dataset | Safe | Danger | Noise |
|---|---|---|---|
| WUSTL-IIoT-2021 | 99.67% | 0.27% | 0.05% |
| UNSW-NB15 | 88.90% | 10.92% | 0.18% |
| CIC-IDS2017 | 98.81% | 1.14% | 0.05% |

## What's in this repo

```
.
├── README.md
├── region_error_analysis_v3.py        # the main experiment script
├── requirements.txt
├── paper/
│   └── Cyber_paper.pdf
└── region_analysis_v3/                # everything the script produces
    ├── 01_k_sensitivity.png
    ├── 02_region_distribution.png
    ├── 03_region_error_heatmap.png
    ├── 04_danger_improvement.png
    ├── 05_noise_persistence.png
    ├── 06_ablation.png
    ├── 07_synthetic_placement.png
    ├── region_results_full.csv
    ├── region_error_summary.csv
    ├── k_sensitivity.csv
    ├── region_distribution.csv
    ├── dataset_characteristics.csv
    ├── ablation_results.csv
    ├── synthetic_placement.csv
    └── statistical_tests.csv
```

The raw datasets aren't included because they're huge (over 1.5 GB together). You'll need to download them yourself, as described below.

## Running it yourself

### 1. Install the dependencies

Python 3.9 or newer works best.

```bash
pip install scikit-learn imbalanced-learn xgboost pandas numpy matplotlib seaborn scipy
```

### 2. Get the datasets

| Dataset | Where to find it |
|---|---|
| UNSW-NB15 | https://research.unsw.edu.au/projects/unsw-nb15-dataset |
| CIC-IDS2017 | https://www.unb.ca/cic/datasets/ids-2017.html (the MachineLearningCSV files) |
| WUSTL-IIoT-2021 | https://www.cse.wustl.edu/~jain/iiot2/index.html |

### 3. Point the script at your data

Open `region_error_analysis_v3.py` and change the paths in Section 0:

```python
WUSTL_PATH     = r"path/to/wustl_iiot_2021.csv"
UNSWNB15_DIR   = r"path/to/UNSW-NB15"
CICIDS2017_DIR = r"path/to/CIC-IDS2017"
OUTPUT_DIR     = r"path/to/region_analysis_v3"
```

### 4. Run it

```bash
python region_error_analysis_v3.py
```

The tables and figures end up in `OUTPUT_DIR`.

### Settings you can tweak

Everything lives in Section 1 of the script:

| Setting | Default | What it does |
|---|---|---|
| `RANDOM_STATE` | 42 | Seed for all random steps |
| `TEST_SIZE` | 0.20 | Size of the stratified test split |
| `K_PRIMARY` | 5 | k used for the main region analysis |
| `K_VALUES` | [5, 10, 15] | k values for the sensitivity check |
| `MAX_SAMPLES` | 200,000 | Rows per dataset (`None` uses everything) |
| `ALPHA` | 0.05 | Significance threshold |

Random Forest uses 100 trees with max depth 15. XGBoost uses 100 trees, max depth 6 and learning rate 0.1. Logistic Regression uses balanced class weights and up to 1000 iterations.

**How long will it take?** Expect roughly 30 to 60 minutes with 50,000 samples, 3 to 6 hours with 200,000, and 10 to 20 hours on the full datasets.

## A note on statistical significance

The Friedman test across techniques gives p = 0.073 for WUSTL-IIoT-2021, p = 0.028 for UNSW-NB15 and p = 0.030 for CIC-IDS2017. The pairwise Wilcoxon tests against no resampling, on overall F1, aren't significant after Bonferroni correction. That fits the story of the paper: the benefit of oversampling shows up in region-level errors, not in overall F1. The numbers are in [`statistical_tests.csv`](region_analysis_v3/statistical_tests.csv).

## Authors

- Janapati Hari Aditya
- Navadeep Kumar Reddy
- Sai Vinay Shyam
- Bidyapati Thiyam

Department of CSE, Amrita Vishwa Vidyapeetham, Amaravati, India

## Citing this work

If this is useful for your own research, please cite:

```
J. H. Aditya, N. K. Reddy, S. V. Shyam, and B. Thiyam,
"Region-Based Analysis of Oversampling Techniques for Imbalanced
Intrusion Detection Datasets."
```

## License

Add a license (MIT is a common choice) before you publish. The datasets come with their own licenses and terms, so please check those too.
