# Housing Price Estimation in Ames Iowa

Machine Learning Algorithms 

Ildar Savzikhanov and Olzhas Elshibay

Can property size, location, age, rooms and amenities predict the recorded sale price of a house in Ames? The target is `SalePrice` in USD. RMSE is primary, supported by MAE and R². The project goal is to reduce mean outer-fold RMSE by at least 10% relative to predicting the training mean. The best measured procedure, the feedforward ANN, reduced it by 59.5%.

## Submission files

| File | Contents |
|---|---|
| `housing_price_final.py` | Executable analysis |
| `housing_price_endterm.py` | Earlier endterm version; use the final script for the current analysis |
| `requirements.txt` | Pinned runtime dependencies |
| `tests/test_data.py` | Data validation regression checks |
| `Housing_Price_Final_Report.docx` | Written study, related work, research proposal and APA references |
| `Housing_Price_Final_Presentation.pdf` | 15 slides in the original Slidesgo design |
| `README.md` | Setup, results and contribution record |
| `train.csv` | Labeled data used by the executable |

## Data and source

The study retains the midterm and endterm theme and labeled dataset. The original source is [Kaggle House Prices Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data), which lists the dataset license as MIT. The course project acquired the CSV and variable dictionary from the mirrors linked by [York University](https://www.eecs.yorku.ca/~huijiang/MLF-Labs/Lab0_Preparation.html). The supplied CSV contains 1,460 historical sales from 2006–2010 and 81 columns. Its SHA-256 is recorded in the generated file `final_outputs/results/run_manifest.json`. The Kaggle competition test file has no observed prices.

The audit validates dates, duplicates, IDs, numeric ranges and positive labels. Missing garage type at zero garage capacity becomes `NoGarage`. Other imputation, scaling and encoding are fitted inside the training split that uses them. The four EDA plots describe the development partition.

## Feature selection

We retained the midterm’s 15-input specification across all predictive models. The domain-guided subset covers the main physical and location attributes and limits input dimensionality on the 1,168 development sales. `Id` and `SalePrice` are excluded from the features. The selection does not use holdout scores or claim to outperform every subset of the 79 candidate columns.

| Group | Model inputs | Why included |
|---|---|---|
| Size and space | `GrLivArea`, `LotArea`, `LotFrontage`, `TotalBsmtSF` | Above-ground living area, plot size, street frontage, and basement space describe different aspects of size. |
| Age and finish | `HouseAge`, `OverallQual` | Age at sale and the overall material and finish rating capture vintage and quality. |
| Location | `Neighborhood` | Distinguishes submarkets within Ames. |
| Layout | `TotRmsAbvGrd`, `FullBath` | Room and bathroom counts capture usable layout beyond total area. |
| Amenities | `GarageCars`, `GarageType`, `CentralAir`, `Fireplaces`, `WoodDeckSF`, `OpenPorchSF` | Parking, cooling, fireplaces, decks, and porches capture practical and outdoor amenities. |

`HouseAge` equals `YrSold − YearBuilt`. The 12 numeric inputs include this derived age. `Neighborhood`, `GarageType`, and `CentralAir` are the three categorical inputs.

## Setup and execution

Tested on **Python 3.12.14 on Linux, CPU**. The run used NumPy 2.3.5, pandas 2.2.3, Matplotlib 3.10.8, scikit-learn 1.8.0, PyTorch 2.10.0+cpu, SciPy 1.17.0, threadpoolctl 3.6.0 and Pillow 12.3.0. Place `train.csv` next to `housing_price_final.py`, then run:

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python housing_price_final.py --data train.csv --output final_outputs
```

On Linux or macOS use `source .venv/bin/activate`; on macOS install `torch==2.10.0` from the regular package index. Analysis uses the local data without network access. The script writes the generated tables and plots to `final_outputs/`. The run uses seed 42 and single-thread numerical execution. Full runs take approximately 1–2 minutes on the tested Linux CPU. Windows setup is provided for convenience.

Execution order:

1. Load labeled data, perform integrity checks and derive row-wise features.
2. Recreate the original split of 1,168 development and 292 legacy records.
3. Evaluate eight procedures across five shared outer folds. Tune applicable hyperparameters using three inner folds.
4. Use a separate internal training split for ANN epoch selection. Restart and refit for the selected length.
5. Lock the winning procedure, tune and refit procedures on development, and score the secondary legacy benchmark.
6. Fit exploratory K-Means and PCA on development features, then generate plots, comparisons and error tables.

## Results

The standalone notebook [Ames Housing Price Prediction: Nested CV, ANN, K-Means & PCA](ames_housing_nested_cv.ipynb) presents the complete analysis with inline plots and computed results. On Kaggle, attach the original **House Prices - Advanced Regression Techniques** competition through **Add Input**, then run all cells on CPU. The notebook reads the competition's mounted `train.csv`; no separate dataset upload or GitHub code download is needed. For local reproduction it reuses this repository's existing `train.csv`.

Rounded metrics from the executable for the shared evaluation protocol. OOF metrics pool 1,168 out-of-fold predictions. Mean outer RMSE is the mean of five fold-level RMSEs. The last column is the original 292-row holdout previously inspected during the midterm.

| Procedure | Outer RMSE ± SD ($) | OOF RMSE ($) | OOF MAE ($) | OOF R² | Legacy RMSE ($) |
|---|---:|---:|---:|---:|---:|
| ANN log-price | 31,277 ± 5,872 | 31,832 | 18,274 | 0.830 | 27,516 |
| KNN tuned | 33,643 ± 2,557 | 33,745 | 20,657 | 0.809 | 33,151 |
| KNN default | 33,912 ± 3,409 | 34,089 | 21,377 | 0.805 | 33,326 |
| Linear regression | 35,383 ± 4,206 | 35,637 | 21,884 | 0.787 | 36,068 |
| Ridge tuned | 35,629 ± 4,732 | 35,947 | 21,890 | 0.783 | 36,426 |
| Decision tree tuned | 39,009 ± 2,676 | 39,104 | 25,178 | 0.744 | 35,451 |
| Decision tree default | 42,997 ± 3,159 | 43,118 | 27,614 | 0.688 | 42,277 |
| Mean baseline | 77,160 ± 3,673 | 77,254 | 56,323 | −0.001 | 87,619 |

The frozen midterm KNN configuration reproduces $32,357.79 RMSE on its historical holdout. It is distinct from the endterm KNN tuned under nested validation. The ANN selected two hidden layers of 32 and 16 units and refit at 97 epochs after internal epoch selection. Two K-Means groups meet the pre-specified minimum-size rule and have silhouette 0.305. The first two PCs explain 59.3% of standardized input variance. Higher-priced houses had the largest ANN dollar MAE, and the lower-priced band had the largest average relative error.

The model comparison uses historical data from one city. The 292-row holdout was held out from Final fitting and had already been inspected during the midterm. The written proposal describes a future study using chronological splits and a boosted-tree benchmark. Its results would be additional evidence.

## Reproduction checks

Run the input validation checks with `python -m unittest discover -s tests -v`.
GitHub Actions runs these checks and validates the command-line entry point on Python 3.11.
Generated output folders and the local virtual environment are excluded from Git; run the analysis to recreate all tables, plots and ANN weights.

Repository verification on Windows with Python 3.11.9 and the pinned dependencies completed successfully on 2026-12-29. The full analysis took 88 seconds, generated 14 plots, and reproduced every rounded metric in the comparison table above. All three data validation tests and `pip check` passed.

Two full executions completed successfully. The final comparison, fold scores, both prediction tables, clustering selection, PCA variance and final ANN training history were byte-for-byte equal across those executions. The rounded results agree with the original Endterm.

## Team roles and AI disclosure

- **Ildar Savzikhanov** handled the data audit, EDA, feature preparation, K-Means and PCA, and also contributed to supervised model tuning and the ANN. Speaking slides are 1–4, 7–9 and 15.
- **Olzhas Elshibay** handled nested cross-validation, supervised model tuning, the ANN, metric comparison, error analysis and the proposed evaluation design. Speaking slides are 5–6 and 10–14.
- We built on our Midterm and Endterm project. We used ChatGPT to help draft and edit the report and presentation, find relevant sources, and check the code and results.

### Contribution record

| Member | Technical contribution | Evidence in the executable and its outputs |
|---|---|---|
| Ildar Savzikhanov | Data audit, EDA, preparation, K-Means, PCA, supervised tuning and ANN | housing_price_final.py: load_data, make_preprocessor, cluster_and_pca, make_procedures, TabularANN; data_audit.json; plots 01–04 and 09–12; results/cluster_profiles.csv; results/pca_variance.csv; ANN histories |
| Olzhas Elshibay | Nested CV, supervised tuning, ANN, metrics and error analysis | housing_price_final.py: predictive_workflow, make_procedures, TabularANN; results/outer_fold_metrics.csv; results/final_comparison.csv; ANN histories; results/largest_oof_errors.csv |
