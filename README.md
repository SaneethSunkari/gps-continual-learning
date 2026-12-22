# Continual Learning for GPS Trajectory Prediction

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)
![Users](https://img.shields.io/badge/Users-33-blue)
![Tasks](https://img.shields.io/badge/Sequential%20Tasks-5-green)
![Continual Learning](https://img.shields.io/badge/Continual%20Learning-6%20Configurations-purple)

[Technical Report](Final%20Report.docx) ·
[Experimental Results](#experimental-results) ·
[Methodology](#experimental-design) ·
[Dataset](#dataset) ·
[Installation](#installation-and-execution) ·
[GPU and CPU Configuration](#3-configure-the-hardware) ·
[Reproducibility](#reproducibility)

---

## Overview

This project investigates continual learning for GPS trajectory prediction using Long Short-Term Memory (LSTM) networks and the Microsoft GeoLife GPS Trajectory Dataset.

The primary objective is to evaluate how continual learning techniques mitigate catastrophic forgetting when trajectory prediction models learn new mobility patterns across sequential tasks.

The experimental framework evaluates five continual learning approaches, comprising six algorithm configurations, against a common sequential learning baseline across 33 independent users, each with five chronological learning tasks.

Among the evaluated configurations, Experience Replay (ER) achieved the lowest final mean geographical prediction error, reducing it from **5,672.69 m to 1,205.91 m**, representing a **78.74% reduction** compared with sequential learning.

### Project Highlights

- LSTM-based GPS trajectory prediction using TensorFlow.
- Independent continual learning experiments across 33 users.
- Five chronological learning tasks per user.
- Six continual learning algorithm configurations.
- Common sequential learning baseline.
- Hyperparameter sensitivity analysis.
- Geographical prediction error and multi-resolution grid accuracy.
- Paired statistical comparisons with Holm correction.
- GPU-based training with configurable CPU execution.
- Reduced processed dataset for smaller experiments.
- Archived experimental results, figures, and statistical tables.
- Complete technical research report.

---

## Experimental Results

### Performance After Task 5

Each user contributes equally to the final evaluation, regardless of the number of available trajectories or test windows. Within each user, task-level results are weighted by their respective test-window counts.

| Method | Selected λ | Mean Error ↓ | Grid Accuracy ↑ (10,000 × 10,000 m²) |
| :--- | ---: | ---: | ---: |
| **Experience Replay (ER)** | — | **1,205.91 m** | **90.95%** |
| Online EWC | 1,000 | 3,134.62 m | 77.17% |
| Standard EWC | 1,000 | 3,212.68 m | 77.19% |
| Synaptic Intelligence (SI) | 0.1 | 4,575.29 m | 72.45% |
| Progressive Neural Networks (PNN) | — | 4,855.42 m | 65.14% |
| Sequential Baseline | — | 5,672.69 m | 66.76% |
| Knowledge Distillation (KD) | 0.1 | 5,794.32 m | 62.74% |

The final comparison aligns baseline records by user, training stage, and test task, retaining one common sequential learning baseline.

### Key Findings

- Experience Replay achieved the lowest mean geographical prediction error.
- ER reduced mean prediction error by **78.74%** compared with sequential learning.
- ER achieved lower prediction error than the baseline for all **33 users**.
- ER achieved **90.95%** grid accuracy at a spatial resolution of 10,000 × 10,000 m².
- At a finer spatial resolution of 100 × 100 m², ER achieved **4.27%** grid accuracy.
- ER achieved a median user error of 750.03 m and a standard deviation of 1,616.41 m.
- Both EWC variants improved mean prediction error compared with the sequential baseline.
- Knowledge Distillation did not outperform the sequential baseline under the selected configuration.
- Prediction performance varies considerably across individual mobility patterns.

Experience Replay revisits previously observed training windows during subsequent tasks, providing direct examples of earlier mobility patterns. EWC and SI instead constrain changes to important model parameters.

The experiments compare the resulting prediction performance but do not isolate replay's additional training volume as a separate experimental factor.

> [!NOTE]
> All reported results correspond to the original 33-user experimental dataset. Training with the reduced dataset included in this repository will not necessarily reproduce these numerical results.

For complete results, refer to the [Technical Report](Final%20Report.docx) and [Experimental Figures and Tables](RESULTS/Final_Report_Plots/).

---

## Experimental Design

### Experimental Configuration

| Component | Configuration |
| :--- | :--- |
| Dataset | Microsoft GeoLife GPS Trajectory Dataset |
| Original users | 182 |
| Selected users | 33 |
| Selected proportion | 18.13% |
| Sequential tasks per user | 5 |
| Total user-task records | 165 |
| Training/testing split | 80% / 20% by trajectory |
| Input observations | 20 |
| Input features | Latitude and longitude |
| Input shape | (20, 2) |
| Prediction target | Point 40 |
| Prediction horizon | 20 observation steps |
| Sliding-window stride | 1 |
| Data normalization | MinMaxScaler |
| LSTM units | 128 |
| Dropout | 0.2 |
| Dense layer | 128 units, ReLU |
| Output layer | Two coordinate values |
| Training loss | Mean Squared Error (MSE) |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Batch size | 128 |
| Epochs per task | 5 |
| Training order | Fixed order without shuffling |
| Evaluation projection | UTM Zone 50N |
| Framework | TensorFlow |
| Evaluation metrics | Geographical prediction error and grid accuracy |

### Data Processing and Training Pipeline

```mermaid
flowchart TD
    A[Microsoft GeoLife GPS Dataset] --> B[User Selection]
    B --> C[Independent User Processing]
    C --> D[Five Chronological Tasks per User]
    D --> E[80% Training / 20% Testing by Trajectory]
    E --> F[Latitude and Longitude Normalization]
    F --> G[Sliding Window Generation]
    G --> H[LSTM-Based Prediction]
    H --> I[Continual Learning Methods]
    I --> J[Sequential Training and Evaluation]
    J --> K[Inverse Normalization]
    K --> L[UTM Coordinate Projection]
    L --> M[Geographical Error and Grid Accuracy]
    M --> N[User-Level Result Aggregation]
    N --> O[Statistical Analysis and Visualization]
```

### User-Based Continual Learning

Each selected user is treated as an independent experimental dataset. GPS trajectories from different users are not combined during model training.

From the original 182 GeoLife users, 33 users were selected based on the following eligibility criteria:

- Five chronological learning tasks per user.
- At least 4,000 training windows per task.
- At least 1,000 testing windows per task.

For each user:

1. GPS trajectories are divided into five chronological learning tasks.
2. Each task is divided into approximately 80% training trajectories and 20% testing trajectories.
3. GPS observations are grouped by trajectory identifier and sorted by timestamp.
4. Latitude and longitude are normalized using MinMaxScaler.
5. Sliding windows are generated independently within each trajectory.
6. The LSTM model is trained sequentially across five tasks.
7. Previously learned tasks are evaluated after each training stage.
8. Predicted and actual coordinates are inverse-transformed to their original geographical scale.
9. Coordinates are projected into UTM Zone 50N for geographical evaluation.
10. Experimental results are saved independently for each user.

Training batches are processed in fixed order without shuffling.

### Data Normalization

The model uses two input features:

- Latitude
- Longitude

Latitude and longitude are independently normalized using MinMaxScaler.

For each user, the scaler is fitted on the combined training records from all five tasks. The same scaler is used to transform the training and testing datasets.

Testing records are not used to fit the scaler.

Because the scaler incorporates training coordinate ranges from later tasks, the experimental framework represents an offline simulation of sequential learning rather than a strictly online continual learning environment.

### Sliding-Window Trajectory Prediction

The LSTM receives 20 consecutive GPS observations, with each observation containing normalized latitude and longitude.

The model predicts a single future GPS coordinate at the 20th observation step after the final input observation.

| Parameter | Value |
| :--- | :--- |
| Input observations | 20 |
| Input features | 2 |
| Input shape | (20, 2) |
| Intervening observations | 19 |
| Prediction target | Point 40 for the first window |
| Prediction horizon | 20 observation steps |
| Sliding-window stride | 1 |
| Minimum trajectory length | 40 observations |
| Output shape | (2,) |

```text
Input Observations             Intervening Observations       Target

P1, P2, ..., P19, P20  ───────  P21, ..., P39  ──────────────  P40

P2, P3, ..., P20, P21  ───────  P22, ..., P40  ──────────────  P41

P3, P4, ..., P21, P22  ───────  P23, ..., P41  ──────────────  P42
```

For a trajectory containing L observations, the number of valid sliding windows is:

$$
N_{\text{windows}}=\max(0,L-39)
$$

Sliding windows are never generated across separate trajectory identifiers.

The prediction horizon is measured in GPS observation steps rather than a fixed time interval because GPS sampling intervals vary.

### LSTM Model Architecture

```mermaid
flowchart TD
    A[Input Sequence: 20 × 2] --> B[LSTM: 128 Units]
    B --> C[Dropout: 0.20]
    C --> D[Dense: 128 Units, ReLU]
    D --> E[Dense: 2 Output Coordinates]
    E --> F[Predicted Normalized Coordinates]
    F --> G[Inverse Normalization]
    G --> H[Latitude and Longitude]
    H --> I[UTM Zone 50N Projection]
    I --> J[Geographical Prediction Error]
    I --> K[Multi-Resolution Grid Accuracy]
```

The model is trained using Mean Squared Error (MSE) in normalized latitude and longitude space.

UTM projection is performed during evaluation after inverse normalization. It is not used as the LSTM input representation.

The geographical evaluation converts coordinates from:

- WGS 84 — EPSG:4326
- UTM Zone 50N — EPSG:32650

The projected easting and northing coordinates are used to calculate geographical prediction error in meters and grid accuracy across seven spatial resolutions.

### Sequential Learning and Evaluation

After completing each training task, the model is evaluated on all tasks learned up to that stage.

| Model Stage | Training Task | Evaluation Tasks |
| :--- | :--- | :--- |
| M1 | Task 1 | Task 1 |
| M2 | Task 2 | Tasks 1–2 |
| M3 | Task 3 | Tasks 1–3 |
| M4 | Task 4 | Tasks 1–4 |
| M5 | Task 5 | Tasks 1–5 |

```text
Initial Model
     │
     ▼
    M0
     │ Train Task 1
     ▼
    M1 ── Evaluate Task 1
     │ Train Task 2
     ▼
    M2 ── Evaluate Tasks 1–2
     │ Train Task 3
     ▼
    M3 ── Evaluate Tasks 1–3
     │ Train Task 4
     ▼
    M4 ── Evaluate Tasks 1–4
     │ Train Task 5
     ▼
    M5 ── Evaluate Tasks 1–5
```

At M5, the five test sets are pooled within each user before averaging across users.

The primary analysis includes all 33 users. A separate sensitivity analysis excludes users `017` and `167` without retuning hyperparameters.

---

## Continual Learning Methods

The experimental framework implements five continual learning approaches, including two variants of Elastic Weight Consolidation, resulting in six algorithm configurations and one sequential learning baseline.

| Method | Abbreviation | Learning Mechanism |
| :--- | :--- | :--- |
| Sequential Learning | Baseline | Trains on consecutive tasks without a dedicated forgetting-prevention mechanism. |
| Experience Replay | ER | Reuses previously observed training windows during subsequent tasks. |
| Standard Elastic Weight Consolidation | Standard EWC | Uses task-specific parameter importance to penalize changes to previously learned weights. |
| Online Elastic Weight Consolidation | Online EWC | Consolidates parameter importance across sequential tasks. |
| Synaptic Intelligence | SI | Estimates parameter importance from contributions during optimization. |
| Knowledge Distillation | KD | Preserves previously learned knowledge through model outputs. |
| Progressive Neural Networks | PNN | Uses progressive network expansion to retain previously learned knowledge. |

Each method notebook includes its own sequential learning baseline. The final comparative analysis retains one matched common baseline.

### Selected Hyperparameter Configurations

| Method | Selected λ |
| :--- | ---: |
| Standard EWC | 1,000 |
| Online EWC | 1,000 |
| Synaptic Intelligence | 0.1 |
| Knowledge Distillation | 0.1 |

The configurations were selected using observed final test performance across users.

> [!IMPORTANT]
> Because hyperparameter selection was informed by test performance, the resulting statistical comparisons should be interpreted as exploratory rather than independent confirmatory evidence.

---

## Evaluation Metrics

### Geographical Prediction Error

Prediction error is calculated as the Euclidean distance between predicted and actual coordinates after projection to UTM Zone 50N.

$$
d_i=\sqrt{(\hat{x}_i-x_i)^2+(\hat{y}_i-y_i)^2}
$$

The mean geographical prediction error is:

$$
\text{Mean Error}=\frac{1}{N}\sum_{i=1}^{N}d_i
$$

Where:

- $\hat{x}_i,\hat{y}_i$ represent the predicted coordinates.
- $x_i,y_i$ represent the actual coordinates.
- $N$ represents the total number of evaluated predictions.
- $d_i$ represents the geographical prediction error in meters.

Lower geographical prediction error indicates that predicted coordinates are closer to their actual locations.

### Grid Accuracy

Grid accuracy measures the percentage of predictions for which the predicted and actual coordinates belong to the same spatial grid cell.

$$
\text{Grid Accuracy}=
\frac{\text{Number of Correct Grid Predictions}}
{\text{Total Number of Predictions}}
\times100
$$

The evaluation uses seven spatial resolutions:

| Grid Size |
| :--- |
| 100 × 100 m² |
| 200 × 200 m² |
| 500 × 500 m² |
| 1,000 × 1,000 m² |
| 2,000 × 2,000 m² |
| 5,000 × 5,000 m² |
| 10,000 × 10,000 m² |

Grid accuracy and geographical prediction error measure different aspects of prediction performance.

Same-cell grid accuracy should not be interpreted as accuracy within a fixed geographical distance threshold.

### User-Level Aggregation

Within each user, final-stage results are weighted by the number of test windows in each task.

$$
E_u=
\frac{\sum_{t=1}^{5}N_{u,t}E_{u,t}}
{\sum_{t=1}^{5}N_{u,t}}
$$

The final mean error is calculated by assigning equal weight to every selected user.

$$
E_{\text{overall}}=\frac{1}{33}\sum_{u=1}^{33}E_u
$$

Where:

- $E_u$ is the pooled mean prediction error for a user.
- $N_{u,t}$ is the number of test windows for a user and task.
- $E_{u,t}$ is the corresponding task-level mean prediction error.

Grid accuracy follows the same aggregation principle.

This prevents users with larger datasets from disproportionately influencing the final comparison.

---

## Dataset

### Microsoft GeoLife GPS Trajectory Dataset

The project uses GPS trajectories collected through Microsoft Research Asia's GeoLife project.

From the original 182 users, 33 users were selected for experimental evaluation.

$$
\text{Selected Users}=\frac{33}{182}\times100=18.13\%
$$

Each selected user is treated as an independent experimental dataset.

Official resources:

- [Microsoft GeoLife Dataset Download](https://www.microsoft.com/en-us/download/details.aspx?id=52367)
- [Microsoft GeoLife GPS Trajectory Dataset User Guide](https://www.microsoft.com/en-us/research/publication/geolife-gps-trajectory-dataset-user-guide/)

### Processed Dataset

A reduced version of the processed experimental dataset is available in this repository.

**[Download DATA.zip](DATA.zip)**

The processed dataset contains user-level training and testing partitions organized into five sequential learning tasks.

| Data Component | Description |
| :--- | :--- |
| `Task_Summary.csv` | Index of users, sequential tasks, and associated datasets. |
| User folders | Individual user trajectory datasets. |
| Training CSV files | Training data for Tasks 1–5. |
| Testing CSV files | Testing data for Tasks 1–5. |

> [!IMPORTANT]
> Some user folders were removed from `DATA.zip` to accommodate GitHub's file-size limits. The public dataset therefore contains fewer users than the original 33-user experimental dataset.

All 33 users are not required to conduct a smaller training experiment. Since each user is processed independently, the experimental notebooks can be configured to train on a single user or a subset of available users.

### Task Summary

`Task_Summary.csv` serves as the data index for the experimental notebooks.

The original experimental dataset contains:

| Component | Count |
| :--- | ---: |
| Users | 33 |
| Tasks per user | 5 |
| User-task records | 165 |
| Training CSV files | 165 |
| Testing CSV files | 165 |

When running experiments with the reduced dataset, `Task_Summary.csv` must reference only the selected, available users and their corresponding data files.

$$
\text{User-Task Records}=\text{Number of Users}\times5
$$

| Available Users | Tasks per User | User-Task Records |
| ---: | ---: | ---: |
| 33 | 5 | 165 |
| 20 | 5 | 100 |
| 10 | 5 | 50 |
| 5 | 5 | 25 |
| 1 | 5 | 5 |

Each selected user must have valid training and testing data for all five tasks.

### Data Organization

The following illustrates the logical organization of the processed dataset.

```text
DATA/
├── Task_Summary.csv
│
├── User_XXX/
│   ├── task_1_train.csv
│   ├── task_1_test.csv
│   ├── task_2_train.csv
│   ├── task_2_test.csv
│   ├── task_3_train.csv
│   ├── task_3_test.csv
│   ├── task_4_train.csv
│   ├── task_4_test.csv
│   ├── task_5_train.csv
│   └── task_5_test.csv
│
├── User_YYY/
│   └── ...
│
└── Other available users/
    └── ...
```

The directory names above are illustrative. Preserve the actual folder names, file names, CSV columns, and paths expected by the experimental notebooks.

> [!NOTE]
> `Task_Summary.csv` alone is not sufficient for training. The corresponding training and testing datasets must also be available.

---

## Repository Structure

```text
gps-continual-learning/
│
├── README.md
├── Final Report.docx
├── DATA.zip
│
├── ER/
│   ├── ER.ipynb
│   └── ER_RESULTS/
│
├── EWC/
│   ├── EWC.ipynb
│   └── EWC_RESULTS/
│
├── SI/
│   ├── SI.ipynb
│   └── SI_RESULTS/
│
├── KD/
│   ├── KD.ipynb
│   └── KD_RESULTS/
│
├── PNN/
│   ├── PNN.ipynb
│   └── PNN_RESULTS/
│
└── RESULTS/
    ├── Report_Plots.ipynb
    └── Final_Report_Plots/
```

### Experimental Notebooks

| Experiment | Notebook | Results |
| :--- | :--- | :--- |
| Experience Replay | [ER.ipynb](ER/ER.ipynb) | [ER_RESULTS](ER/ER_RESULTS/) |
| Standard and Online EWC | [EWC.ipynb](EWC/EWC.ipynb) | [EWC_RESULTS](EWC/EWC_RESULTS/) |
| Synaptic Intelligence | [SI.ipynb](SI/SI.ipynb) | [SI_RESULTS](SI/SI_RESULTS/) |
| Knowledge Distillation | [KD.ipynb](KD/KD.ipynb) | [KD_RESULTS](KD/KD_RESULTS/) |
| Progressive Neural Networks | [PNN.ipynb](PNN/PNN.ipynb) | [PNN_RESULTS](PNN/PNN_RESULTS/) |
| Statistical Analysis and Visualization | [Report_Plots.ipynb](RESULTS/Report_Plots.ipynb) | [Final_Report_Plots](RESULTS/Final_Report_Plots/) |

---

## Installation and Execution

### 1. Install Dependencies

Clone the repository:

```bash
git clone https://github.com/SaneethSunkari/gps-continual-learning.git

cd gps-continual-learning
```

Create a Python virtual environment:

```bash
python -m venv .venv
```

Activate the environment on macOS or Linux:

```bash
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install the required dependencies:

```bash
python -m pip install --upgrade pip

python -m pip install jupyter tensorflow numpy pandas scikit-learn pyproj joblib scipy matplotlib
```

| Dependency | Purpose |
| :--- | :--- |
| Jupyter | Interactive notebook execution |
| TensorFlow | Neural network training |
| NumPy | Numerical computation |
| pandas | Dataset processing |
| scikit-learn | Data preprocessing and evaluation |
| pyproj | Geographical coordinate projection |
| joblib | Object serialization |
| SciPy | Statistical analysis |
| Matplotlib | Experimental visualization |

> [!NOTE]
> Dependency versions are not pinned. Review the notebook imports and verify TensorFlow and hardware compatibility before running the experiments.

### 2. Prepare the Dataset

Download and extract [DATA.zip](DATA.zip).

On macOS or Linux:

```bash
unzip DATA.zip
```

Locate the directory containing `Task_Summary.csv` and the associated user-level training and testing datasets.

When using the reduced dataset:

1. Identify the available user folders.
2. Open `Task_Summary.csv`.
3. Remove or filter out records corresponding to unavailable user folders.
4. Verify that every selected user has all five sequential tasks.
5. Confirm that the corresponding training and testing CSV files exist.
6. Preserve the original CSV column names and required data format.
7. Update the data-path setting in the experimental notebook.
8. Adjust any hardcoded user-count and task-count validation checks.

The original ER notebook checks for exactly 33 users and 165 user-task records.

These assertions must be adjusted when running experiments with fewer users. Review the other experimental notebooks for equivalent fixed-size assumptions.

> [!IMPORTANT]
> The selected users and task records in `Task_Summary.csv` must match the available datasets. References to missing user folders or unavailable CSV files may cause execution errors.

### 3. Configure the Hardware

The experimental notebooks were originally configured for GPU-based training using TensorFlow.

GPU execution is recommended because training multiple users, sequential tasks, and hyperparameter configurations is computationally intensive.

CPU execution is also possible after modifying the notebook's hardware configuration and GPU-specific validation checks.

#### Option A: GPU Execution (Recommended)

The original ER notebook uses the following GPU configuration:

```python
GPU_ID = "2"
```

Change the GPU ID according to the available hardware.

For example, if the system has only one compatible GPU:

```python
GPU_ID = "0"
```

To verify GPU availability:

```python
import tensorflow as tf

gpus = tf.config.list_physical_devices("GPU")

print("Available GPUs:", gpus)
print("Number of GPUs:", len(gpus))
```

The original ER notebook expects exactly one visible GPU.

Ensure that the selected GPU is available and that the installed TensorFlow environment supports GPU acceleration.

TensorFlow GPU installation requirements depend on the operating system, hardware, and TensorFlow version.

Refer to the official [TensorFlow Installation Guide](https://www.tensorflow.org/install).

#### Option B: CPU Execution

If a compatible GPU is unavailable, configure TensorFlow to use the CPU.

Restart the Jupyter kernel and replace the original GPU configuration cell with the following code.

Execute this cell before any other TensorFlow imports or model initialization.

```python
import os

# Disable CUDA GPU visibility
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import tensorflow as tf

# Disable all TensorFlow-visible GPUs
tf.config.set_visible_devices([], "GPU")

# Verify hardware configuration
print("Execution mode: CPU")
print("Available CPUs:", tf.config.list_physical_devices("CPU"))
print("Visible GPUs:", tf.config.get_visible_devices("GPU"))
```

Expected output:

```text
Execution mode: CPU
Available CPUs: [PhysicalDevice(name='/physical_device:CPU:0', device_type='CPU')]
Visible GPUs: []
```

The exact CPU device listing may vary depending on the system.

Remove or comment out any GPU-specific assertions, such as:

```python
assert len(tf.config.list_physical_devices("GPU")) == 1
```

Also review and remove or modify any subsequent GPU-specific configuration, including:

- GPU device selection.
- GPU memory-growth configuration.
- GPU memory-limit configuration.
- GPU-only runtime checks.
- Explicit GPU device assignments.

For example, change:

```python
with tf.device("/GPU:0"):
    # Model training
```

To:

```python
with tf.device("/CPU:0"):
    # Model training
```

Alternatively, remove the explicit device assignment and allow TensorFlow to select the available CPU automatically.

> [!IMPORTANT]
> Restart the Jupyter kernel before switching between GPU and CPU execution. Hardware visibility must be configured before TensorFlow initializes its runtime.

> [!WARNING]
> CPU-based training may take significantly longer than GPU-based training. Start with one user and one hyperparameter configuration before executing larger experiments.

#### Hardware Requirements Summary

| Operation | GPU | CPU |
| :--- | :--- | :--- |
| Experience Replay training | Recommended | Requires configuration changes |
| Standard EWC training | Recommended | Requires configuration changes |
| Online EWC training | Recommended | Requires configuration changes |
| Synaptic Intelligence training | Recommended | Requires configuration changes |
| Knowledge Distillation training | Recommended | Requires configuration changes |
| Progressive Neural Networks training | Recommended | Requires configuration changes |
| Data preprocessing | Not required | Supported |
| Result aggregation | Not required | Supported |
| Statistical analysis | Not required | Supported |
| Figure generation | Not required | Supported |

The original experiments were configured for GPU execution. CPU compatibility requires appropriate configuration changes and has not been independently validated across all experimental notebooks.

### 4. Configure the Experiment

Open the desired experimental notebook in Jupyter.

Review the following settings before execution:

- Dataset directory.
- Task summary file.
- Available users.
- User-count and task-count validation checks.
- Output directory.
- GPU or CPU configuration.
- Model hyperparameters.
- Continual learning hyperparameters.
- Resume settings.

The original paths and hardware settings reflect the environment used during the experiments.

For a smaller experiment, select only the available users and the desired hyperparameter configuration.

Preserve the original model architecture and training parameters when attempting to reproduce the original experimental methodology.

### 5. Execute the Notebook

Start Jupyter:

```bash
jupyter notebook
```

Open the desired experimental notebook and run its cells sequentially.

The experimental workflow processes each selected user independently.

```mermaid
flowchart TD
    A[Task_Summary.csv] --> B[Identify Available Users]
    B --> C[Select One User]
    C --> D[Load Training and Testing Tasks]
    D --> E[Data Preprocessing]
    E --> F[Sliding Window Generation]
    F --> G[Sequential LSTM Training]
    G --> H[Continual Learning Evaluation]
    H --> I[Save User Results]
    I --> J{More Users Available?}
    J -->|Yes| C
    J -->|No| K[Complete Experiment]
```

Each method includes its own sequential learning baseline and saves experimental outputs to its corresponding results directory.

> [!CAUTION]
> Back up existing experimental outputs before rerunning the notebooks. Keep newly generated reduced-dataset results separate from the original 33-user experimental results.

Execution with the reduced archive depends on the completeness of the remaining datasets and the notebook configuration. Reduced-dataset execution has not been independently verified.

---

## Statistical Analysis and Visualization

The original experimental figures and statistical tables can be regenerated directly from the existing experimental result CSV files.

**Model retraining, GPU hardware, raw GPS data, and `Task_Summary.csv` are not required for this step.**

### 1. Install Analysis Dependencies

If only statistical analysis and visualization are required:

```bash
python -m pip install jupyter numpy pandas scipy matplotlib
```

### 2. Open the Analysis Notebook

Navigate to the `RESULTS/` directory:

```bash
cd RESULTS

jupyter notebook
```

Open:

[Report_Plots.ipynb](RESULTS/Report_Plots.ipynb)

### 3. Configure Input Results

The plotting notebook searches the five method result directories, including nested folders.

| Method | Result Directory |
| :--- | :--- |
| ER | `ER/ER_RESULTS/` |
| EWC | `EWC/EWC_RESULTS/` |
| SI | `SI/SI_RESULTS/` |
| KD | `KD/KD_RESULTS/` |
| PNN | `PNN/PNN_RESULTS/` |

Combined result exports take precedence over separate stage or user files.

For consistent comparisons, retain one matched experimental run per method.

Alternatively, use the notebook's `OVERRIDE` dictionary to select specific combined result exports.

Do not mix reduced-dataset results with the original 33-user results when regenerating the original figures and statistical comparisons.

### 4. Generate Figures and Tables

Run all cells in the analysis notebook.

Generated figures and statistical tables are saved in:

**[RESULTS/Final_Report_Plots/](RESULTS/Final_Report_Plots/)**

### Result Files

| File | Description |
| :--- | :--- |
| `All_Users_All_Stages_Grid_Accuracy.csv` | Combined records containing training stage, test task, sample count, geographical error, and grid accuracies. |
| `M5_per_user.csv` | Pooled final-stage evaluation records for individual users. |
| `summary.csv` | Descriptive statistics for the evaluated configurations. |
| `lambda_sweep.csv` | Results for nonzero hyperparameter configurations. |
| `paired_tests.csv` | User-matched statistical comparisons. |

---

## Statistical Evaluation

The statistical analysis compares continual learning methods using matched observations from the same 33 users.

Eleven method pairs across eight evaluation metrics produce **88 paired comparisons** in the primary Holm correction.

The separate **Holm 96** column includes the additional direct comparison between Standard EWC and Online EWC at each metric.

For geographical prediction error:

$$
\text{Improvement}=
\text{Reference Error}-\text{Compared Method Error}
$$

For grid accuracy:

$$
\text{Improvement}=
\text{Compared Method Accuracy}-\text{Reference Accuracy}
$$

Grid accuracy improvements are expressed in percentage points.

Positive improvement favors the compared method.

### Experience Replay versus Sequential Learning

| Statistical Measure | Reported Value |
| :--- | ---: |
| Users with lower ER error | 33 / 33 |
| Mean error reduction | 4,466.78 m |
| Percentage reduction | 78.74% |
| Unadjusted paired 95% confidence interval | 2,977.32–5,956.23 m |
| Holm-adjusted p-value | 0.0000468 |

Error bars represent unadjusted 95% t intervals unless explicitly identified as standard deviations.

Because hyperparameter selection was informed by test performance, statistical comparisons are exploratory.

No cross-user transfer was evaluated.

---

## Reproducibility

### Dataset Requirements

| Activity | Task Summary | Training and Testing Data | Existing Results |
| :--- | :---: | :---: | :---: |
| Train a single user | Required | Required | Not required |
| Train multiple users | Required | Required | Not required |
| Reproduce the original experiments | Required | Full dataset required | Not required |
| Regenerate experimental figures | Not required | Not required | Required |
| Regenerate statistical comparisons | Not required | Not required | Required |
| Review the technical report | Not required | Not required | Not required |

Existing result files may also be required when resuming a previous training run.

### Original Dataset versus Public Dataset

| Component | Original Experiments | Public Repository |
| :--- | :--- | :--- |
| Number of users | 33 | Reduced subset |
| Tasks per user | 5 | Five required per selected user |
| User-task records | 165 | Depends on available users |
| Training and testing data | Complete experimental dataset | Reduced dataset |
| Task summary | Original user-task index | Must match available users |
| Experimental results | Original 33-user results | Archived original results |
| Hardware | GPU-based training | GPU or CPU after configuration |
| Exact numerical reproduction | Original experimental configuration | Not guaranteed |

The original raw GeoLife dataset alone does not necessarily recreate the exact preprocessed trajectory splits used in the experiments.

### Reproduction Options

#### Test the Single-User Experiment (User 153)

For a smaller end-to-end training and evaluation run, use the dedicated notebooks in [`Single user/`](Single%20user/). These implement the sequential baseline and continual learning methods for one user across all five tasks.

1. Install the dependencies described in [Installation and Execution](#installation-and-execution).
2. From the repository root, extract the included dataset:

   ```bash
   unzip 'Single user/USER_153.zip' -d 'Single user'
   ```

3. Open a notebook using the links below. Set `DATA_DIR` in its configuration cell to `Path('../USER_153')` when running from the notebook's own method directory. For another working directory, use the absolute path to the extracted `USER_153` folder. This directory contains `task_1_train.csv` through `task_5_train.csv` and the corresponding test files.
4. Select the appropriate TensorFlow device, then restart the kernel and run all cells. Review the generated stage-wise errors, grid accuracies, and final results. Repeat with the other methods to compare retention on the same user.

| Method | Single-user notebook |
| :--- | :--- |
| Experience Replay (ER) | [ER.ipynb](Single%20user/ER/ER.ipynb) |
| Standard and Online EWC | [EWC.ipynb](Single%20user/EWC/EWC.ipynb) |
| Synaptic Intelligence (SI) | [SI.ipynb](Single%20user/SI/SI.ipynb) |
| Knowledge Distillation (KD) | [KD.ipynb](Single%20user/KD/KD.ipynb) |
| Progressive Neural Networks (PNN) | [PNN.ipynb](Single%20user/PNN/PNN.ipynb) |

The single-user experiment is suitable for testing the implementation and inspecting learning behavior. The reported 33-user aggregate metrics require the original multi-user experiments.

#### Run a Smaller Experiment

Use the available user folders in `DATA.zip`, configure `Task_Summary.csv`, adjust the notebook's validation checks, select GPU or CPU execution, and execute the selected continual learning method.

#### Analyze the Original Results

Use the existing experimental result CSV files and `Report_Plots.ipynb` to regenerate figures, descriptive statistics, and paired statistical comparisons.

No GPU or training dataset is required.

#### Reproduce the Complete Experiments

Obtain the full processed 33-user dataset, including all five training and testing tasks per user, and reproduce the original experimental settings and computational environment.

---

## Limitations

| Consideration | Limitation |
| :--- | :--- |
| Dataset completeness | Some user folders were removed from the public dataset to accommodate GitHub's file-size limits. |
| Task summary configuration | `Task_Summary.csv` must reference available users and valid training and testing datasets. |
| Dataset validation | Hardcoded user-count and task-count checks must be adjusted when running a smaller subset. |
| Reduced-data experiments | Results generated using fewer users should not be treated as a reproduction of the original 33-user experiments. |
| Data preparation | The raw GeoLife dataset does not necessarily reproduce the exact preprocessed splits. |
| Software environment | Dependency versions are not pinned. |
| GPU configuration | GPU selection and hardware checks reflect the original experimental environment. |
| CPU execution | Requires hardware configuration changes and has not been independently validated across all notebooks. |
| Computational cost | Training on a CPU may significantly increase execution time. |
| Configuration | Data paths, output paths, and resume settings may require modification. |
| Coordinate scaling | The scaler uses training partitions from future tasks, limiting strictly online interpretation. |
| Hyperparameter selection | Selected configurations were informed by observed test performance. |
| Statistical inference | Paired statistical comparisons are exploratory. |
| Replay training volume | The additional training volume introduced by replay was not isolated as a separate experimental factor. |
| Spatial accuracy | Coarse grid accuracy does not necessarily imply low geographical prediction error. |
| User variability | Aggregate means may conceal substantial differences between individual users. |
| Generalization | No cross-user transfer was evaluated. |
| Sensitivity analysis | Users 017 and 167 were excluded in a separate analysis without retuning hyperparameters. |

Different datasets, computational environments, hardware configurations, or experimental settings may produce different results.

Exact numerical reproduction should not be assumed when using the reduced dataset or a different computational environment.

---

## Technical Report

### A Comparative Study of Continual Learning for GPS Trajectory Prediction

The complete technical report provides detailed coverage of:

- Catastrophic forgetting and continual learning.
- GPS trajectory data preprocessing.
- User-based sequential task generation.
- LSTM architecture and training methodology.
- Continual learning algorithms.
- Hyperparameter sensitivity analysis.
- Geographical prediction error.
- Multi-resolution grid accuracy.
- Statistical comparisons.
- Experimental findings and limitations.

**[Read or Download the Complete Technical Report](Final%20Report.docx)**

---

## References and Attribution

GPS trajectories originate from Microsoft Research Asia's GeoLife project.

- [Microsoft GeoLife GPS Trajectory Dataset](https://www.microsoft.com/en-us/download/details.aspx?id=52367)
- [GeoLife GPS Trajectory Dataset User Guide](https://www.microsoft.com/en-us/research/publication/geolife-gps-trajectory-dataset-user-guide/)
- [TensorFlow Documentation](https://www.tensorflow.org/)
- [TensorFlow Installation Guide](https://www.tensorflow.org/install)
- [Complete Technical Report](Final%20Report.docx)

References for the continual learning algorithms, LSTM architecture, and statistical methods are included in the technical report.

Consult the original dataset documentation and applicable terms when obtaining or using the data.

---

**Topics:** Continual Learning · Deep Learning · GPS Trajectory Prediction · LSTM · Experience Replay · Elastic Weight Consolidation · Synaptic Intelligence · Knowledge Distillation · Progressive Neural Networks · Catastrophic Forgetting · TensorFlow · Spatiotemporal Data Analysis

[Back to Top](#continual-learning-for-gps-trajectory-prediction)
