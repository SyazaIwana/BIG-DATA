# Scalable Credit Card Fraud Detection: CPU Exact Greedy vs GPU Histogram XGBoost

TPD 3753 Big Data Analytics and Development, Track A (UPNM).

This project compares three XGBoost configurations on a large, highly imbalanced credit card transaction dataset:

| Role | Configuration |
|---|---|
| Baseline | CPU Exact Greedy (`tree_method="exact"`) |
| Control | CPU Histogram (`tree_method="hist"`) |
| Scalable | GPU Histogram (`tree_method="hist"`, `device="cuda"`) |

All three use identical preprocessing, hyperparameters and seed (42). Training is benchmarked on 25%, 50%, 75% and 100% of the training data.

## Key results (Colab T4, mean of 3 runs, 100% of training data)

| Model | Train time (s) | Speed-up | Peak RAM (GB) |
|---|---|---|---|
| CPU Exact Greedy | 133.3 | 1x | 1.64 |
| CPU Histogram | 19.3 | 6.9x | 1.48 |
| GPU Histogram | 2.34 | 57x | 1.47 |

Final tuned GPU model on the independent test set (555,719 transactions): average precision 0.862, precision 0.820, recall 0.777, F1 0.798.

## Data

The data are **not stored in this repository**. They come from Kaggle:

- Dataset: [Credit Card Transactions Fraud Detection (kartik2112)](https://www.kaggle.com/datasets/kartik2112/fraud-detection)
- Files: `fraudTrain.csv` (1,296,675 rows) and `fraudTest.csv` (555,719 rows), 23 raw columns, no missing values or duplicates.
- The data are synthetic (Sparkov simulator).

`big_data_gp_assignment.ipynb` downloads the dataset with `kagglehub` and writes the cleaned files `train_clean.csv` and `test_clean.csv`.

## Notebooks

| Notebook | Purpose |
|---|---|
| `big_data_gp_assignment.ipynb` | Download data from Kaggle, basic checks, export `train_clean.csv` and `test_clean.csv` |
| `Credit Card Fraud Detection.ipynb` | Feature engineering, chronological split, the three models, tuning, ablation, test evaluation, deployment bundle |
| `ROLE_4_CPU_GPU_BENCHMARKING_SYAZWANI.ipynb` | Benchmark: training time, RAM, VRAM and inference latency at 25/50/75/100% |
| `Credit Card Fraud Detection Live Demo.ipynb` | Live demo: single-transaction and batch fraud prediction from the saved model |

Figures: `RUNTIME SCALING.png`, `MEMORY SCALINF.png`, `LOG SCALE TRAINING.png`.

## How to reproduce

The notebooks were run on **Google Colab with a T4 GPU** (Python 3.13, XGBoost 3.4.1, CuPy 14). Run them in this order:

1. **Data preparation.** Open `big_data_gp_assignment.ipynb` in Colab and run all cells. It downloads the data and creates `train_clean.csv` and `test_clean.csv`.
2. **Place the cleaned files in Google Drive** at `MyDrive/FraudDemo/` (create the folder). The other notebooks read `train_clean.csv` and `test_clean.csv` from there.
3. **Modelling.** Switch the runtime to **T4 GPU**, open `Credit Card Fraud Detection.ipynb` and run all cells. Outputs (models, results, figures, deployment bundle) are saved under `MyDrive/FraudDemo/Role_3_Modeling/`.
4. **Benchmark.** Open `ROLE_4_CPU_GPU_BENCHMARKING_SYAZWANI.ipynb` (T4 GPU) and run all cells. It searches your Drive for `train_clean.csv` and `test_clean.csv`. Training times depend on the Colab machine, so absolute numbers will differ slightly between runs.
5. **Live demo.** Run `Credit Card Fraud Detection Live Demo.ipynb`. It needs the files created in step 3 (`Fraud_Detection_Deployment.zip` and `live_demo/*.csv` under `Role_3_Modeling`).

Note: the notebooks use Google Drive paths, so they are meant to run in Colab, not locally. Running on CPU only is possible for the CPU models, but the GPU model and the benchmark need a CUDA GPU.

## Limitations

- Single T4 GPU and a 2-core Colab CPU. The speed-up may be smaller against a many-core CPU.
- Synthetic dataset.
- Average precision drops by about 0.04 from validation to test (fraud rate 0.58% in training vs 0.39% in test).

## Team

Nur Syaza Iwana binti Kodri, Nursyasya Farzana binti Mohd Faizal, Dania Balqis binti Mohd Salamon, Nur Syazwani binti Nor Al Fansol Soldain, Natasha Zidni 'Ilma binti Mohd Norsham.
