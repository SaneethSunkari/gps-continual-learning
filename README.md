# Continual Learning for GPS Trajectory Prediction

[Technical Report](Final%20Report.docx) · [Results](#experimental-results) · [Methodology](#experimental-design) · [Dataset](#dataset) · [Installation](#run-the-project) · [GPU and CPU Configuration](#3-configure-the-hardware) · [Reproducibility](#reproducibility)

## Overview

This project investigates continual learning for GPS trajectory prediction using Long Short-Term Memory (LSTM) networks and the Microsoft GeoLife GPS Trajectory Dataset.

The primary objective is to evaluate how continual learning techniques mitigate catastrophic forgetting when trajectory prediction models learn new mobility patterns across sequential tasks.

The experimental framework evaluates five continual learning approaches against a common sequential learning baseline across 33 independent users, each with five sequential learning tasks.

Among the evaluated configurations, Experience Replay (ER) achieved the lowest final mean geographical prediction error, reducing it from **5,672.69 m to 1,205.91 m**, representing a **78.74% reduction** compared with sequential learning.

### Features

- LSTM-based GPS trajectory prediction using TensorFlow.
- Independent user-based continual learning.
- Five sequential learning tasks per user.
- Five continual learning approaches, including two EWC variants.
- Hyperparameter sensitivity analysis.
- Geographical prediction error and multi-resolution grid accuracy.
- Paired statistical comparisons with Holm correction.
- GPU-based training with configurable CPU execution.
- Reduced processed dataset for smaller experiments.
- Original experimental results, figures, and statistical tables.
- Complete technical report.

---

## Experimental Results

### Performance after Task 5

Each user contributes equally to the final evaluation, regardless of the number of available trajectories or test windows. Within each user, task results are weighted by their respective test-window counts.

| Method | Selected λ | Mean Error ↓ | Grid Accuracy ↑ (10 km) |
| :--- | ---: | ---: | ---: |
| **Experience Replay (ER)** | — | **1,205.91 m** | **90.95%** |
| Online EWC | 1,000 | 3,134.62 m | 77.17% |
| Standard EWC | 1,000 | 3,212.68 m | 77.19% |
| Synaptic Intelligence (SI) | 0.1 | 4,575.29 m | 72.45% |
| Progressive Neural Networks (PNN) | — | 4,855.42 m | 65.14% |
| Sequential Baseline | — | 5,672.69 m | 66.76% |
| Knowledge Distillation (KD) | 0.1 | 5,794.32 m | 62.74% |

The final comparison aligns baseline records by user, training stage, and test task, retaining one common sequential baseline.

### Key Findings

- Experience Replay achieved the lowest mean geographical prediction error.
- ER reduced mean prediction error by 78.74% compared with sequential learning.
- ER achieved lower prediction error than the baseline for all 33 users.
- ER achieved 90.95% grid accuracy at a spatial resolution of 10,000 m × 10,000 m.
- At a finer resolution of 100 m × 100 m, ER achieved 4.27% grid accuracy.
- ER achieved a median user error of 750.03 m and a standard deviation of 1,616.41 m.
- Prediction performance varies considerably across individual mobility patterns.

Experience Replay revisits previously observed training windows during subsequent tasks, providing direct examples of earlier mobility patterns. EWC and SI instead constrain changes to important model parameters.

The experiments compare the resulting prediction performance but do not isolate replay's additional training volume as a separate experimental factor.

> [!NOTE]
> All reported results correspond to the original 33-user experimental dataset. Training with the reduced dataset included in this repository will not necessarily reproduce these numerical results.

For complete results, refer to the [Technical Report](Final%20Report.docx) and [generated figures and tables](RESULTS/Final_Report_Plots/).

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
| Input sequence | 20 GPS observations |
| Prediction target | Point 40 |
| Prediction horizon | 20 observations after the input window |
| Sliding-window stride | 1 observation |
| LSTM units | 128 |
| Dropout | 0.2 |
| Dense layer | 128 units with ReLU activation |
| Output layer | Two coordinate values |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Batch size | 128 |
| Epochs per task | 5 |
| Coordinate projection | UTM Zone 50N |
| Framework | TensorFlow |
| Evaluation metrics | Geographical prediction error and grid accuracy |

### Data Processing and Training Pipeline

```mermaid
flowchart TD
    A[Microsoft GeoLife GPS Dataset] --> B[User Selection]
    B --> C[Independent User Processing]
    C --> D[Five Sequential Tasks per User]
    D --> E[80% Training / 20% Testing by Trajectory]
    E --> F[Coordinate Projection and Scaling]
    F --> G[Sliding Window Generation]
    G --> H[LSTM-Based Prediction]
    H --> I[Continual Learning Methods]
    I --> J[Sequential Training and Evaluation]
    J --> K[User-Level Result Aggregation]
    K --> L[Statistical Analysis and Visualization]
```

### User-Based Learning

Each selected user is treated as an independent experimental dataset.

GPS trajectories from different users are not combined during model training.

For each user:

1. Trajectories are divided into five sequential tasks.
2. Each task is divided into 80% training and 20% testing data by trajectory.
3. GPS coordinates are projected into UTM coordinates.
4. Input and target sequences are generated using sliding windows.
5. The model is trained sequentially across five tasks.
6. Previously learned tasks are evaluated after each training stage.
7. Experimental results are saved independently for each user.

### Trajectory Prediction

A sliding window of 20 consecutive GPS observations is used to predict the coordinates of the 20th observation after the input window.

```text
Input observations             Prediction horizon          Target

P1, P2, ..., P19, P20  ───────  P21, ..., P39  ───────────  P40

P2, P3, ..., P20, P21  ───────  P22, ..., P40  ───────────  P41

P3, P4, ..., P21, P22  ───────  P23, ..., P41  ───────────  P42
```

The prediction horizon is defined in observations rather than seconds. Its elapsed duration depends on the GPS sampling interval.

One coordinate scaler is fitted to each user's five training partitions. This includes ranges from future training tasks and limits interpretation as a strictly online continual learning experiment.

### Sequential Learning and Evaluation

After completing each training task, the model is evaluated on all tasks learned up to that stage.

| Model Stage | Training Task | Evaluation Tasks |
| :--- | :--- | :--- |
| M1 | Task 1 | Task 1 |
| M2 | Task 2 | Tasks 1–2 |
| M3 | Task 3 | Tasks 1–3 |
| M4 | Task 4 | Tasks 1–4 |
| M5 | Task 5 | Tasks 1–5 |

At M5, the five test sets are pooled within each user before averaging across users.

The primary analysis includes all 33 users. A separate sensitivity analysis excludes users `017` and `167` without retuning hyperparameters.

---

## Continual Learning Methods

The experimental framework implements five continual learning approaches, including two variants of Elastic Weight Consolidation, and a sequential learning baseline.

| Method | Abbreviation | Learning Mechanism |
| :--- | :--- | :--- |
| Sequential Learning | Baseline | Trains on consecutive tasks without a dedicated forgetting-prevention mechanism. |
| Experience Replay | ER | Reuses previously observed training windows during subsequent tasks. |
| Standard Elastic Weight Consolidation | Standard EWC | Uses task-specific parameter importance to penalize changes to previously learned weights. |
| Online Elastic Weight Consolidation | Online EWC | Consolidates parameter importance across sequential tasks. |
| Synaptic Intelligence | SI | Estimates parameter importance from contributions during optimization. |
| Knowledge Distillation | KD | Preserves previously learned knowledge through model outputs. |
| Progressive Neural Networks | PNN | Uses progressive network expansion to retain previously learned knowledge. |

Each method notebook includes its own sequential baseline. The final comparative analysis retains one matched baseline.

---

## Evaluation Metrics

### Geographical Prediction Error

Prediction error is calculated as the Euclidean distance between the predicted and actual coordinates after projection to UTM Zone 50N.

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
\frac{\text{Number of correct grid predictions}}
{\text{Total number of predictions}}
\times100
$$

The evaluation uses seven spatial resolutions:

| Grid Size |
| :--- |
| 100 m × 100 m |
| 200 m × 200 m |
| 500 m × 500 m |
| 1,000 m × 1,000 m |
| 2,000 m × 2,000 m |
| 5,000 m × 5,000 m |
| 10,000 m × 10,000 m |

Grid accuracy and geographical prediction error measure different aspects of prediction performance.

Same-cell grid accuracy should not be interpreted as accuracy within a fixed geographical distance threshold.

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

It identifies the users, their sequential tasks, and the corresponding training and testing datasets.

The original experimental dataset contains:

| Component | Count |
| :--- | ---: |
| Users | 33 |
| Tasks per user | 5 |
| User-task records | 165 |
| Training CSV files | 165 |
| Testing CSV files | 165 |

When running experiments with the reduced dataset, `Task_Summary.csv` must reference only the selected, available users and their corresponding data files.

The required number of user-task records is:

$$
\text{User-Task Records}=\text{Number of Users}\times5
$$

For example:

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

## Run the Project

### Experimental Notebooks

| Experiment | Notebook |
| :--- | :--- |
| Experience Replay | [ER.ipynb](ER/ER.ipynb) |
| Standard and Online EWC | [EWC.ipynb](EWC/EWC.ipynb) |
| Synaptic Intelligence | [SI.ipynb](SI/SI.ipynb) |
| Knowledge Distillation | [KD.ipynb](KD/KD.ipynb) |
| Progressive Neural Networks | [PNN.ipynb](PNN/PNN.ipynb) |
| Statistical Analysis and Visualization | [Report_Plots.ipynb](RESULTS/Report_Plots.ipynb) |

### 1. Install Dependencies

Clone or download the repository and create a Python environment with the required dependencies.

```bash
python -m pip install jupyter tensorflow numpy pandas scikit-learn pyproj joblib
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

> [!NOTE]
> Dependency versions are not pinned. Review the notebook imports and verify TensorFlow and hardware compatibility before running the experiments.

### 2. Prepare the Dataset

Download and extract [DATA.zip](DATA.zip).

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

Refer to the official installation documentation:

[TensorFlow Installation Guide](https://www.tensorflow.org/install)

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

If the notebook contains equivalent GPU validation checks, disable or modify them for CPU execution.

Also review and remove or modify any subsequent GPU-specific configuration, including:

- GPU device selection.
- GPU memory-growth configuration.
- GPU memory-limit configuration.
- GPU-only runtime checks.
- Explicit GPU device assignments.

For example, if a notebook explicitly assigns operations to a GPU:

```python
with tf.device("/GPU:0"):
    # Model training
```

Change the device assignment to:

```python
with tf.device("/CPU:0"):
    # Model training
```

Alternatively, remove the explicit device assignment and allow TensorFlow to select the available CPU automatically.

> [!IMPORTANT]
> Restart the Jupyter kernel before switching between GPU and CPU execution. Hardware visibility must be configured before TensorFlow initializes its runtime.

> [!WARNING]
> CPU-based training may take significantly longer than GPU-based training, particularly when processing multiple users, sequential tasks, and hyperparameter configurations.

For CPU-based experimentation, consider starting with one user and one hyperparameter configuration before executing larger experiments.

#### Hardware Requirements Summary

| Operation | GPU | CPU |
| :--- | :---: | :---: |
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

Each method includes its own sequential baseline and saves experimental outputs to its corresponding results directory.

| Method | Output Directory |
| :--- | :--- |
| ER | [ER/ER_RESULTS/](ER/ER_RESULTS/) |
| EWC | [EWC/EWC_RESULTS/](EWC/EWC_RESULTS/) |
| SI | [SI/SI_RESULTS/](SI/SI_RESULTS/) |
| KD | [KD/KD_RESULTS/](KD/KD_RESULTS/) |
| PNN | [PNN/PNN_RESULTS/](PNN/PNN_RESULTS/) |

> [!CAUTION]
> Back up existing experimental outputs before rerunning the notebooks. Keep newly generated reduced-dataset results separate from the original 33-user experimental results.

Execution with the reduced archive depends on the completeness of the remaining datasets and the notebook configuration. Reduced-dataset execution has not been independently verified.

---

## Statistical Analysis and Visualization

The original experimental figures and statistical tables can be regenerated directly from the existing experimental result CSV files.

**Model retraining, GPU hardware, raw GPS data, and `Task_Summary.csv` are not required for this step.**

### 1. Install Analysis Dependencies

```bash
python -m pip install numpy pandas scipy matplotlib
```

If Jupyter is not already installed:

```bash
python -m pip install jupyter
```

### 2. Open the Analysis Notebook

Navigate to the `RESULTS/` directory:

```bash
cd RESULTS
```

Start Jupyter:

```bash
jupyter notebook
```

Open:

[RESULTS/Report_Plots.ipynb](RESULTS/Report_Plots.ipynb)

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
\text{Improvement}=\text{Reference Error}-\text{Compared Method Error}
$$

For grid accuracy:

$$
\text{Improvement}=\text{Compared Method Accuracy}-\text{Reference Accuracy}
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

### Hyperparameter Selection

The final comparative analysis uses the following selected nonzero hyperparameter configurations:

| Method | Selected λ |
| :--- | ---: |
| Standard EWC | 1,000 |
| Online EWC | 1,000 |
| Synaptic Intelligence | 0.1 |
| Knowledge Distillation | 0.1 |

The configurations were selected using observed final test performance across users.

> [!IMPORTANT]
> Because hyperparameter selection was informed by test performance, the statistical comparisons should be interpreted as exploratory rather than independent confirmatory evidence.

No cross-user transfer was evaluated.

---

## Repository Structure

```text
.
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

| Path | Description |
| :--- | :--- |
| [ER/](ER/) | Experience Replay implementation and experimental results. |
| [EWC/](EWC/) | Standard and Online EWC implementations and experimental results. |
| [SI/](SI/) | Synaptic Intelligence implementation and experimental results. |
| [KD/](KD/) | Knowledge Distillation implementation and experimental results. |
| [PNN/](PNN/) | Progressive Neural Networks implementation and experimental results. |
| [RESULTS/](RESULTS/) | Statistical analysis, result aggregation, and visualization. |
| [DATA.zip](DATA.zip) | Reduced processed GPS trajectory dataset. |
| [Final Report.docx](Final%20Report.docx) | Complete technical report. |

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

<!--
Maintenance notes:

The original experimental results and configurations have been retained.
Personal and academic identification details have been omitted to maintain
a project-focused repository README.

GPU and CPU configuration instructions have been included. The CPU code
provides a standard TensorFlow configuration for disabling GPU visibility,
but end-to-end CPU execution has not been tested across all notebooks.

The exact number of users remaining in DATA.zip has not been independently
verified. The task summary, data paths, CSV columns, and notebook validation
checks must be verified before executing reduced-dataset experiments.

The example dataset directory structure is illustrative.

Repository paths and relative links have not been independently verified.
The technical report link assumes Final Report.docx is located in the
repository root.
-->
