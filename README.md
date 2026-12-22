# Continual Learning for GPS Trajectory Prediction

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white) ![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)

Master's project by **Saneeth Sunkari**, University of Massachusetts Dartmouth, supervised by Prof. Debarun Das.

This project compares continual learning techniques for LSTM-based GPS trajectory prediction using Microsoft's GeoLife dataset. The original study evaluates 33 users across five sequential tasks, using 20 consecutive GPS observations to predict a location 20 steps beyond the input window.

The research focuses on catastrophic forgetting: a model's ability to learn new mobility patterns while preserving prediction performance on previously learned routes.

[Results](#results) · [Methodology](#methodology) · [Dataset](#dataset) · [Repository](#repository) · [CPU/GPU setup](#2-choose-cpu-or-gpu) · [Single-user testing](#3-single-user-experiments-user-153) · [Multi-user testing](#4-multi-user-experiments) · [Final report](Final%20Report.docx)

## Methodology

### Experimental design

Each user is modeled independently. The user's trajectories are partitioned into five chronological tasks and split into approximately 80% training and 20% testing trajectories. Windows are generated within each trajectory, preserving the chronological order.

```text
Input: P1 ... P20        Gap: P21 ... P39        Target: P40
```

The input consists of normalized latitude and longitude. The LSTM predicts two continuous coordinates, which are inverse-transformed and projected into UTM Zone 50N for evaluation.

| Setting | Value |
| :--- | :--- |
| Original / selected GeoLife users | 182 / 33 |
| Tasks per user | 5 |
| Input shape | 20 × 2 |
| Prediction horizon | 20 observation steps |
| Sliding-window stride | 1 |
| Architecture | LSTM (128), Dropout (0.20), Dense (128, ReLU), Dense (2) |
| Loss and optimizer | MSE, Adam (0.001) |
| Batch size / epochs per task | 128 / 5 |
| Normalization | MinMaxScaler, fitted on training records |
| Random seed | 42 |

### Continual learning methods

| Method | Knowledge retention mechanism |
| :--- | :--- |
| Sequential baseline | Train on the current task without explicit retention mechanisms. |
| Experience Replay (ER) | Reuse historical training examples alongside new observations. |
| Standard EWC | Penalize changes to parameters important to earlier tasks using Fisher information. |
| Online EWC | Consolidate accumulated parameter importance into a single regularization estimate. |
| Synaptic Intelligence (SI) | Estimate parameter importance from contributions to past optimization. |
| Knowledge Distillation (KD) | Preserve predictions of a frozen teacher model while learning the next task. |
| Progressive Neural Networks (PNN) | Freeze previous columns and add a new column with lateral connections for each task. |

The original experiments sweep λ values of 0.1, 1, 10, 100 and 1,000 for EWC, SI and KD. ER stores up to 9,000 windows per preceding task.

### Sequential evaluation

```text
Training stage   Held-out test tasks
M1 (Task 1)      T1
M2 (Task 2)      T1  T2
M3 (Task 3)      T1  T2  T3
M4 (Task 4)      T1  T2  T3  T4
M5 (Task 5)      T1  T2  T3  T4  T5
```

The same evaluation protocol is applied to all methods. Prediction performance is assessed using geographical error in meters and same-cell grid accuracy at seven spatial resolutions (100, 200, 500, 1,000, 2,000, 5,000 and 10,000 m side lengths). Final task results are weighted by window count within each user, and users receive equal weight in the aggregate.

## Results

Experience Replay reduced mean geographical error by **78.74%** compared with the sequential baseline, improving results for all 33 users.

| Method | Mean error (m) ↓ | 10 km grid accuracy ↑ |
| :--- | ---: | ---: |
| **Experience Replay (ER)** | **1,205.91** | **90.95%** |
| Online EWC | 3,134.62 | 77.17% |
| Standard EWC | 3,212.68 | 77.19% |
| Synaptic Intelligence (SI) | 4,575.29 | 72.45% |
| Progressive Neural Networks (PNN) | 4,855.42 | 65.14% |
| Sequential baseline | 5,672.69 | 66.76% |
| Knowledge Distillation (KD) | 5,794.32 | 62.74% |

![Final mean error comparison](RESULTS/Final_Report_Plots/01_mean_error_ci.png)

![Grid accuracy across seven spatial resolutions](RESULTS/Final_Report_Plots/02_grid_accuracy.png)

### Key findings

- ER has the lowest mean error and the highest average grid accuracy across all seven resolutions.
- ER achieves 81.95% grid accuracy at 5 km and 90.95% at 10 km.
- Online EWC achieves the second-lowest mean error, followed by Standard EWC.
- Both EWC variants improve as λ increases across the tested range. SI and KD perform best at λ = 0.1.
- User-level variability is substantial, particularly for Users 017 and 167. The report includes sensitivity analyses and task-specific comparisons.
- Paired t-tests with Holm–Bonferroni correction support the observed ER advantage over the evaluated alternatives. These comparisons are exploratory because hyperparameter selection used observed test results.

See the [complete figures and tables](RESULTS/Final_Report_Plots/) for confidence intervals, error distributions, sensitivity analysis and paired comparisons.

## Dataset

The original GeoLife study contains 182 users. This project uses 33 selected users, each with five training and testing trajectory datasets. The repository includes a reduced processed dataset in `DATA.zip`, together with the dedicated User 153 archive for single-user testing.

Each user directory contains ten CSV files, from `task_1_train.csv` and `task_1_test.csv` through `task_5_train.csv` and `task_5_test.csv`. Preserve the trajectory identifiers, timestamps and coordinate columns when preparing data for the notebooks.

Official dataset resources: [Download](https://www.microsoft.com/en-us/download/details.aspx?id=52367) and [Dataset user guide](https://www.microsoft.com/en-us/research/publication/geolife-gps-trajectory-dataset-user-guide/).

## Repository

| Directory | Contents |
| :--- | :--- |
| [ER](ER/), [EWC](EWC/), [SI](SI/), [KD](KD/), [PNN](PNN/) | Multi-user training notebooks and results |
| [Single user](Single%20user/) | Single-user experiments and sample data |
| [RESULTS](RESULTS/) | Analysis notebook, statistical tables and figures |
| [DATA.zip](DATA.zip) | Reduced processed dataset |
| [Final Report](Final%20Report.docx) | Complete methodology and research findings |

## Installation and execution

All ten training notebooks share a portable configuration in `experiment_setup.py`. They automatically locate the repository, extract missing data from the included archives and choose the first available GPU, or CPU when no GPU is detected.

### 1. Set up the environment

```bash
git clone https://github.com/SaneethSunkari/gps-continual-learning.git
cd gps-continual-learning
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows PowerShell, use `.venv\Scripts\Activate.ps1` to activate the environment.

For an NVIDIA GPU on Linux or WSL2, install the GPU requirements instead:

```bash
nvidia-smi
python -m pip install -r requirements-gpu.txt
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

See the [TensorFlow installation guide](https://www.tensorflow.org/install/pip) for driver and Python compatibility. CPU execution is suitable for macOS and systems without a supported GPU.

### 2. Choose CPU or GPU

The default is automatic selection. To explicitly request a device, set the environment variable before starting Jupyter.

| Mode | macOS / Linux / WSL2 | Windows PowerShell |
| :--- | :--- | :--- |
| Automatic (default) | `export GPS_DEVICE=auto` | `$env:GPS_DEVICE="auto"` |
| CPU | `export GPS_DEVICE=cpu` | `$env:GPS_DEVICE="cpu"` |
| GPU | `export GPS_DEVICE=gpu` | `$env:GPS_DEVICE="gpu"` |

To select a particular NVIDIA GPU, use `export GPS_GPU=0` or `$env:GPS_GPU="0"`. Only specify a GPU allocated to you. A requested GPU that TensorFlow cannot find produces a clear error. Automatic mode falls back to CPU.

Start the notebooks from the active environment:

```bash
python -m jupyter notebook
```

### 3. Single-user experiments (User 153)

Open any of these notebooks and select **Kernel → Restart & Run All**:

| Method | Notebook |
| :--- | :--- |
| Experience Replay | [ER.ipynb](Single%20user/ER/ER.ipynb) |
| Standard and Online EWC | [EWC.ipynb](Single%20user/EWC/EWC.ipynb) |
| Synaptic Intelligence | [SI.ipynb](Single%20user/SI/SI.ipynb) |
| Knowledge Distillation | [KD.ipynb](Single%20user/KD/KD.ipynb) |
| Progressive Neural Networks | [PNN.ipynb](Single%20user/PNN/PNN.ipynb) |

The notebooks extract the ten required CSVs from `Single user/USER_153.zip` when necessary and use the requested device. Each experiment trains and evaluates five sequential tasks. New results are saved under `runs/single/<method>/`.

A single-user CPU experiment is a useful starting point. On a supported GPU, the same notebook runs with the same hyperparameters.

### 4. Multi-user experiments

The top-level notebooks use all available users listed in `DATA.zip` by default. Each will extract missing data automatically and adjust user-count checks to the actual selected dataset.

| Method | Notebook |
| :--- | :--- |
| Experience Replay | [ER.ipynb](ER/ER.ipynb) |
| Standard and Online EWC | [EWC.ipynb](EWC/EWC.ipynb) |
| Synaptic Intelligence | [SI.ipynb](SI/SI.ipynb) |
| Knowledge Distillation | [KD.ipynb](KD/KD.ipynb) |
| Progressive Neural Networks | [PNN.ipynb](PNN/PNN.ipynb) |

For a smaller experiment, choose users before launching Jupyter:

```bash
export GPS_USERS=034,042,153
python -m jupyter notebook
```

PowerShell equivalent: `$env:GPS_USERS="034,042,153"`. Leave `GPS_USERS` unset for all available users. The public archive contains 21 users and each selected user must have five tasks.

New multi-user results are saved under `runs/multi/<method>/`. The original notebooks support resuming eligible saved results. Set `GPS_RUN_DIR` to a different directory before launching Jupyter to keep independent experiments separate (for example, CPU vs GPU or a different user selection). Restart the Jupyter server when changing environment variables.

CPU training can take considerably longer than GPU training, so start with a small subset. To compare methods, use the same user selection and hyperparameters.

## Reproducibility

The results above use the original 33-user dataset. The public dataset is a reduced subset for running smaller experiments. To reproduce the original figures and statistical comparisons from archived results, open [Report_Plots.ipynb](RESULTS/Report_Plots.ipynb).

The archived result CSV files include stage-wise and final performance for the original experiments. The analysis notebook regenerates the geographical error and grid accuracy figures, λ sensitivity, user distributions, confidence intervals and paired statistical tests.

Limitations include the 33-user selection, the reduced public dataset, the use of all five tasks' training records for normalization in the original study, fixed-seed training, test-informed hyperparameter selection and grid-origin sensitivity. See the [final report](Final%20Report.docx) for the complete discussion and references.

Dataset source: [Microsoft GeoLife GPS Trajectory Dataset](https://www.microsoft.com/en-us/download/details.aspx?id=52367).
