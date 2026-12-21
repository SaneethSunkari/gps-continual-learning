# Continual Learning for GPS Trajectory Prediction

This repository accompanies a comparative study of continual learning for GPS trajectory prediction using LSTM networks and the Microsoft GeoLife GPS Trajectory Dataset. It compares sequential learning with Experience Replay (ER), Elastic Weight Consolidation (standard and online EWC), Synaptic Intelligence (SI), Knowledge Distillation (KD), and Progressive Neural Networks (PNN).

## Study at a glance

Trajectories from 33 selected users are processed independently. Each user's data is organized into five sequential tasks, with an 80/20 train/test split by trajectory. A sliding window of 20 observations predicts the coordinates of the 20th observation after the input window. After each training stage, the model is evaluated on previously learned tasks.

Performance is measured by geographical prediction error and grid accuracy at seven resolutions from 100 m to 10,000 m. The report's primary analysis uses all 33 users; a sensitivity analysis excludes users 017 and 167 without retuning hyperparameters. Tasks are weighted by test windows within a user, and users are weighted equally.

## Repository contents

| Path | Purpose |
| --- | --- |
| [ER/ER.ipynb](ER/ER.ipynb) | Sequential baseline and experience replay; outputs in `ER/ER_RESULTS/`. |
| [EWC/EWC.ipynb](EWC/EWC.ipynb) | Baseline, standard EWC and online EWC; outputs in `EWC/EWC_RESULTS/`. |
| [SI/SI.ipynb](SI/SI.ipynb) | Baseline and synaptic intelligence; outputs in `SI/SI_RESULTS/`. |
| [KD/KD.ipynb](KD/KD.ipynb) | Baseline and knowledge distillation; outputs in `KD/KD_RESULTS/`. |
| [PNN/PNN.ipynb](PNN/PNN.ipynb) | Baseline and progressive neural networks; outputs in `PNN/PNN_RESULTS/`. |
| [RESULTS/Report_Plots.ipynb](RESULTS/Report_Plots.ipynb) | Aggregates existing result CSVs and generates report figures and tables. |
| [RESULTS/Final_Report_Plots/](RESULTS/Final_Report_Plots/) | Generated report plots and derived tables. |
| [DATA.zip](DATA.zip) | Packaged, reduced dataset. See the data note below. |

## Data

`DATA.zip` contains the packaged data. Some data points were removed to fit the repository's file-size limit, so do not assume the archive reproduces the full study dataset or the reported numbers exactly. The source is the [Microsoft GeoLife GPS Trajectory Dataset](https://www.microsoft.com/en-us/research/publication/geolife-gps-trajectory-dataset-user-guide/); consult its documentation and terms when obtaining or using the original data.

Extract `DATA.zip` and locate the directory containing `Task_Summary.csv` and the referenced task data. Point each experiment notebook's data-path setting to that directory. The ER notebook checks for 33 users and 165 user-task records; missing or reduced inputs may fail its assertions or change results.

## Run the experiments

Clone this repository and extract `DATA.zip`, or prepare the full processed data in the layout expected by the notebooks.

Create a Python environment with Jupyter, TensorFlow, NumPy, pandas, scikit-learn, pyproj and joblib. For example: `python -m pip install jupyter tensorflow numpy pandas scikit-learn pyproj joblib`. The repository does not provide a pinned environment, so check the imports and TensorFlow/GPU compatibility for your system.

Open the desired method notebook in Jupyter. Before running, review its data and output paths, GPU selection, hyperparameters and resume settings. Paths and hardware settings reflect the original environment. In particular, `ER.ipynb` sets `GPU_ID = "2"` and expects exactly one visible GPU; select an appropriate device or adapt and validate the GPU check for CPU execution.

Run the cells in order. Each method includes its own sequential baseline and writes results to its corresponding `*_RESULTS` directory. Back up existing outputs before rerunning, and inspect the resume setting to decide whether to continue or start a fresh run.

## Regenerate report figures

The plotting notebook can run from existing result CSVs; it does not require model training or raw GPS data. Install NumPy, pandas, SciPy and Matplotlib (`python -m pip install numpy pandas scipy matplotlib`), start Jupyter in `RESULTS/`, open `Report_Plots.ipynb`, and run all cells.

It searches the five method result directories, including nested folders. Combined exports take precedence over separate stage or user files. Keep one matched run per method, or set the notebook's `OVERRIDE` dictionary to select specific combined exports. Figures and tables are written to `RESULTS/Final_Report_Plots/`.

The combined `All_Users_All_Stages_Grid_Accuracy.csv` files record stage, test task, sample count, geographical error and grid accuracies. The derived `M5_per_user.csv` contains pooled final-stage records; `summary.csv` contains descriptive statistics; `lambda_sweep.csv` records the nonzero configurations; and `paired_tests.csv` contains user-matched comparisons. The primary Holm adjustment covers 88 comparisons; the separate Holm 96 column adds the direct comparison of EWC variants at each metric.

## Interpreting the reported results

In the report, ER had the lowest mean geographical error among the evaluated configurations: 1,205.91 m, compared with 5,672.69 m for the sequential baseline and 3,134.62 m for online EWC. The final comparison aligns baseline rows by user, stage and test task, retains one baseline, and selects lambda = 1,000 for both EWC variants and lambda = 0.1 for SI and KD. These are study results, not guaranteed outputs of a new run.

Statistical comparisons are exploratory: hyperparameter selection was informed by observed test performance. Error bars are unadjusted 95% t intervals unless marked as standard deviations. Different data, paths, environments or settings can change the results.

## Attribution

Saneeth Sunkari, *A Comparative Study of Continual Learning for GPS Trajectory Prediction*, final master's project report, University of Massachusetts Dartmouth. The study uses the Microsoft GeoLife GPS Trajectory Dataset.
