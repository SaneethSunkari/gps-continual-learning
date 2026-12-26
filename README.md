[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25665528.svg)](https://doi.org/10.5281/zenodo.25665528)

> **Read the paper:** [Final_Report.pdf](Final_Report.pdf) — Sunkari, S. (2026). *A Comparative Study of Continual Learning for GPS Trajectory Prediction.* Master's Project, University of Massachusetts Dartmouth. Advisor: Debarun Das. DOI: [10.5281/zenodo.25665528](https://doi.org/10.5281/zenodo.25665528)

**Headline result:** Experience Replay reduced mean geographical error from **5,672.69 m to 1,205.91 m (−78.74%)** versus sequential training, was best for **all 33 GeoLife users**, and reached **90.95% grid accuracy at 10 km**.

## Cite this work

Use the **Cite this repository** button (powered by `CITATION.cff`), or BibTeX: see `citation.bib`.

# Continual Learning for GPS Trajectory Prediction

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white) ![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)

Master's project by **Saneeth Sunkari**, University of Massachusetts Dartmouth, supervised by Prof. Debarun Das.

This project compares continual learning techniques for LSTM-based GPS trajectory prediction using Microsoft's GeoLife dataset. The original study evaluates 33 users across five sequential tasks, using 20 consecutive GPS observations to predict a location 20 steps beyond the input window.

The research focuses on catastrophic forgetting: a model's ability to learn new mobility patterns while preserving prediction performance on previously learned routes.

[Results](#results) · [Methodology](#methodology) · [Dataset](#dataset) · [Repository](#repository) · [CPU/GPU setup](#2-configure-cpu-or-gpu-execution) · [Single-user testing](#3-test-with-a-single-user-user-153) · [Multi-user testing](#4-run-the-multi-user-experiments) · [Final report](Final%20Report.docx)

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

```text
gps-continual-learning/
├── README.md
├── Final Report.docx
├── DATA.zip                        # Multi-user processed dataset
├── ER/
│   ├── ER.ipynb
│   └── ER_RESULTS/
├── EWC/
│   ├── EWC.ipynb
│   └── EWC_RESULTS/
├── SI/
│   ├── SI.ipynb
│   └── SI_RESULTS/
├── KD/
│   ├── KD.ipynb
│   └── KD_RESULTS/
├── PNN/
│   ├── PNN.ipynb
│   └── PNN_RESULTS/
├── Single user/                    # Dedicated testing with User 153
│   ├── USER_153.zip
│   ├── ER/
│   │   ├── ER.ipynb
│   │   └── ER_Common_Baseline_Results/
│   ├── EWC/
│   │   ├── EWC.ipynb
│   │   └── EWC_Common_Baseline_Results/
│   ├── SI/
│   │   ├── SI.ipynb
│   │   └── SI_Common_Baseline_Results/
│   ├── KD/
│   │   ├── KD.ipynb
│   │   └── KD_Common_Baseline_Results/
│   └── PNN/
│       ├── PNN.ipynb
│       └── PNN_Common_Baseline_Results/
└── RESULTS/
    ├── Report_Plots.ipynb
    ├── Final_Report_Plots/
    └── Final_Report_Plots.zip
```

The top-level method folders contain the multi-user experiments. Use [Single user/](Single%20user/) for single-user testing, [RESULTS/](RESULTS/) for statistical analysis and figures, and [Final Report.docx](Final%20Report.docx) for the complete research methodology and findings.

## Installation and execution

### 1. Create a Python environment

```bash
git clone https://github.com/SaneethSunkari/gps-continual-learning.git
cd gps-continual-learning
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install jupyter ipykernel numpy pandas scikit-learn pyproj joblib scipy matplotlib folium
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1` instead of `source`. Choose one of the TensorFlow installations below, then launch Jupyter using `python -m jupyter notebook`. Select the kernel associated with the environment you created.

### 2. Configure CPU or GPU execution

| Hardware | Installation | Notebook configuration |
| :--- | :--- | :--- |
| CPU (Linux, Windows, macOS) | `tensorflow` | Hide visible GPUs before initialization |
| NVIDIA GPU (Linux or WSL2) | `tensorflow[and-cuda]` | Select an available GPU and enable memory growth |

#### CPU execution

Install TensorFlow and verify that Python can import it:

```bash
python -m pip install tensorflow
python -c "import tensorflow as tf; print(tf.__version__); print(tf.config.list_physical_devices('CPU'))"
```

In the first notebook cell, before any TensorFlow imports, use:

```python
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

import tensorflow as tf
tf.config.set_visible_devices([], 'GPU')
print('CPU:', tf.config.list_physical_devices('CPU'))
print('Visible GPUs:', tf.config.get_visible_devices('GPU'))
```

For the **multi-user ER, KD, SI and PNN notebooks**, replace their original `GPU_ID = "2"` and GPU initialization block with this CPU block. The original block raises an error unless exactly one GPU is visible and accesses GPU memory-growth settings. EWC and the single-user notebooks can use the CPU block before their existing TensorFlow imports. Restart the kernel after changing device settings.

CPU training can take considerably longer. Start with one user, and reduce batch size only if memory is insufficient. Changes to batch size or epochs affect comparability with the original experiments.

#### NVIDIA GPU execution

Use a compatible NVIDIA driver on Linux or WSL2, then install TensorFlow with CUDA dependencies:

```bash
nvidia-smi
python -m pip install 'tensorflow[and-cuda]'
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

The last command should list at least one GPU. Use `nvidia-smi` to identify the GPU index available to you. In a notebook's first cell, before TensorFlow is imported, use:

```python
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'  # Change to your allocated GPU index

import tensorflow as tf
gpus = tf.config.list_physical_devices('GPU')
if not gpus:
    raise RuntimeError('No TensorFlow GPU detected')
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)
print('GPU:', gpus)
```

The original multi-user ER, KD, SI and PNN notebooks specify GPU 2. Select GPU 0 on a typical single-GPU machine or the authorized GPU index on a shared server. EWC and the single-user notebooks can use this initialization block before their existing TensorFlow imports. TensorFlow renumbers the selected visible GPU to logical GPU 0.

On Windows, use WSL2 for current NVIDIA GPU support. On macOS, CPU execution is the straightforward supported configuration for these instructions. For platform-specific requirements and Python compatibility, see the [official TensorFlow installation guide](https://www.tensorflow.org/install/pip).

### 3. Test with a single user (User 153)

Extract the dedicated archive from the repository root:

```bash
unzip 'Single user/USER_153.zip' -d 'Single user'
python -m jupyter notebook
```

Open a notebook in its method directory:

- [Experience Replay](Single%20user/ER/ER.ipynb)
- [Standard and Online EWC](Single%20user/EWC/EWC.ipynb)
- [Synaptic Intelligence](Single%20user/SI/SI.ipynb)
- [Knowledge Distillation](Single%20user/KD/KD.ipynb)
- [Progressive Neural Networks](Single%20user/PNN/PNN.ipynb)

For EWC, SI, KD and PNN, set `DATA_DIR = Path('../USER_153')` in the configuration cell when running from the method's directory, or use the absolute path to the extracted dataset. For ER, additionally update the ten direct `pd.read_csv('../task_...csv')` calls to read from `../USER_153/` and update its later `DATA_DIR` setting.

1. Select CPU or GPU using the configuration in Step 2.
2. Verify that all ten train/test CSV files are present in the User 153 directory. Use `Path.cwd()` if you need to confirm the notebook's working directory.
3. Choose the desired output directory, using a separate folder for new experiments.
4. Restart the kernel and run all cells in order. Each method trains across five tasks and evaluates previously learned tasks after every training stage.
5. Inspect the final M5 geographical error, grid accuracy and stage-wise results. Repeat with other methods using the same dataset and settings.

### 4. Run the multi-user experiments

Extract the processed dataset from the repository root:

```bash
unzip DATA.zip
python -m jupyter notebook
```

The archive contains `DATA/Task_Summary.csv` and available `DATA/User_XXX/` directories. Open the corresponding top-level notebook in [ER](ER/ER.ipynb), [EWC](EWC/EWC.ipynb), [SI](SI/SI.ipynb), [KD](KD/KD.ipynb) or [PNN](PNN/PNN.ipynb).

In the notebook's configuration cell, set:

```python
from pathlib import Path
DATA_DIR = Path('../DATA').resolve()  # When running inside a top-level method folder
assert (DATA_DIR / 'Task_Summary.csv').is_file()
```

To train a subset, filter the loaded summary before constructing `users`. Preserve the original user IDs and task counts:

```python
summary = pd.read_csv(DATA_DIR / 'Task_Summary.csv', dtype={'user_id': str})
summary['user_id'] = summary['user_id'].str.zfill(3)
selected_users = ['034', '042', '153']  # Example available users
summary = summary[summary['user_id'].isin(selected_users)].copy()
users = sorted(summary['user_id'].unique())
assert set(users) == set(selected_users)
assert len(summary) == len(users) * 5
assert not summary.duplicated(['user_id', 'task']).any()
```

For all available users, omit the selection filter. Verify that each selected user has the expected Task 1–5 train/test files. Replace hardcoded checks for 33 users and 165 task rows with checks based on the selected users. In EWC, also replace the final hardcoded 7,260-row check with `len(users) * 20 * (1 + 2 * (len(LAMBDA_VALUES) - 1))` for the baseline and two EWC variants.

1. Apply the CPU or GPU configuration in Step 2. For CPU, smaller subsets are a practical starting point. On GPU, larger subsets can be trained sequentially.
2. Set a fresh output directory and disable `RESUME` for a fresh run. Some notebooks have additional resume cells, so review those settings as well.
3. Confirm the task list, model parameters and λ sweep. Keep the original settings for comparable runs.
4. Restart the kernel and execute the training cells in order. Subsequent aggregation and cross-method comparison cells expect compatible result files. Run the comparison cells after the matching methods have finished.
5. Review the stage-wise CSVs and final M5 results generated in the selected output directory.

The public archive has fewer users than the original 33-user study. Run smaller experiments on CPU or GPU using the available data, and retain separate output directories for new results. Exact original numerical reproduction requires the full experimental dataset and compatible software and hardware.

## Reproducibility

The results above use the original 33-user dataset. The public dataset is a reduced subset for running smaller experiments. To reproduce the original figures and statistical comparisons from archived results, open [Report_Plots.ipynb](RESULTS/Report_Plots.ipynb).

The archived result CSV files include stage-wise and final performance for the original experiments. The analysis notebook regenerates the geographical error and grid accuracy figures, λ sensitivity, user distributions, confidence intervals and paired statistical tests.

Limitations include the 33-user selection, the reduced public dataset, the use of all five tasks' training records for normalization in the original study, fixed-seed training, test-informed hyperparameter selection and grid-origin sensitivity. See the [final report](Final%20Report.docx) for the complete discussion and references.

Dataset source: [Microsoft GeoLife GPS Trajectory Dataset](https://www.microsoft.com/en-us/download/details.aspx?id=52367).
