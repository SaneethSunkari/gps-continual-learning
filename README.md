# Continual Learning for GPS Trajectory Prediction

**Saneeth Sunkari** · M.S. in Data Science · University of Massachusetts Dartmouth  
Master’s project supervised by **Prof. Debarun Das** · December 2026

[Final Report](Final%20Report.docx) · [Experimental Notebooks](#experimental-notebooks) · [Results](#results-after-task-5) · [Figures and Tables](RESULTS/Final_Report_Plots/) · [Data Access](#dataset) · [Reproducibility](#limitations-and-reproducibility)

**Can a trajectory prediction model learn new travel patterns without forgetting previously learned routes?**

This project investigates continual learning for GPS trajectory prediction using Long Short-Term Memory (LSTM) networks and the Microsoft GeoLife GPS Trajectory Dataset. Models are trained independently for 33 selected users across five sequential learning tasks.

Among the evaluated configurations, Experience Replay (ER) achieved the lowest final mean geographical prediction error, reducing it from **5,672.69 m to 1,205.91 m** compared with sequential learning — a **78.74% reduction**.

---

## Results after Task 5

Each user contributes equally to the final evaluation, regardless of the number of available trajectories or test windows. Within each user, task results are weighted by their respective test-window counts.

| Configuration | Selected λ | Mean Error ↓ | Grid Accuracy ↑ (10 km) |
| :--- | ---: | ---: | ---: |
| **Experience Replay (ER)** | — | **1,205.91 m** | **90.95%** |
| Online EWC | 1,000 | 3,134.62 m | 77.17% |
| Standard EWC | 1,000 | 3,212.68 m | 77.19% |
| Synaptic Intelligence (SI) | 0.1 | 4,575.29 m | 72.45% |
| Progressive Neural Networks (PNN) | — | 4,855.42 m | 65.14% |
| Sequential Baseline | — | 5,672.69 m | 66.76% |
| Knowledge Distillation (KD) | 0.1 | 5,794.32 m | 62.74% |

The final comparison aligns baseline records by user, training stage, and test task, retaining one common sequential baseline.

**What changes with spatial resolution?** ER achieved 90.95% accuracy using a 10,000 × 10,000 m² grid, compared with 4.27% using a 100 × 100 m² grid. A prediction can fall within the correct coarse grid cell while still having a substantial geographical error.

**How representative is the mean?** ER's median user error was 750.03 m, with a standard deviation of 1,616.41 m. The difference between the mean and median highlights the variability in prediction performance across individual users.

**Why might replay help?** Experience Replay revisits previously observed training windows during subsequent tasks, providing direct examples of earlier travel patterns. EWC and SI instead constrain changes to important model parameters. The experiments compare the resulting prediction performance but do not isolate replay's additional training volume as a separate factor.

The reported values are study results, not guaranteed outputs of a new experimental run.

For the complete evaluation, see the [Final Report](Final%20Report.docx) and [generated figures and tables](RESULTS/Final_Report_Plots/).

---

## Experimental Design

The study evaluates continual learning across five sequential tasks for each selected user.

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
| Output | Two coordinate values |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Batch size | 128 |
| Epochs per task | 5 |
| Coordinate projection | UTM Zone 50N |
| Evaluation metrics | Geographical prediction error and grid accuracy |

### Data Processing and Training Pipeline

```mermaid
flowchart TD
    A[Microsoft GeoLife GPS Dataset] --> B[33 Selected Users]
    B --> C[Independent User Processing]
    C --> D[Five Sequential Tasks per User]
    D --> E[80% Training / 20% Testing by Trajectory]
    E --> F[Coordinate Projection and Scaling]
    F --> G[Sliding Window Generation]
    G --> H[LSTM-Based Prediction]
    H --> I[Continual Learning Methods]
    I --> J[Evaluation After Each Task]
    J --> K[Final User-Level Aggregation]
    K --> L[Statistical Analysis and Reporting]
```

### Trajectory Prediction

Each user's trajectories are processed independently. Trajectories from different users are not combined during model training.

A sliding window of 20 consecutive observations is used to predict the coordinates of the 20th observation after the input window.

```text
Input observations             Prediction horizon          Target

P1, P2, ..., P19, P20  ───────  P21, ..., P39  ───────────  P40

P2, P3, ..., P20, P21  ───────  P22, ..., P40  ───────────  P41

P3, P4, ..., P21, P22  ───────  P23, ..., P41  ───────────  P42
```

The prediction horizon is defined in observations rather than seconds. Its elapsed duration therefore depends on the GPS sampling interval.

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

The study compares five continual learning approaches, including two variants of Elastic Weight Consolidation, against sequential learning.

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
d_i = \sqrt{(\hat{x}_i-x_i)^2+(\hat{y}_i-y_i)^2}
$$

The mean geographical prediction error is:

$$
\text{Mean Error}=\frac{1}{N}\sum_{i=1}^{N}d_i
$$

Lower geographical error indicates that predicted coordinates are closer to their actual locations.

### Grid Accuracy

Grid accuracy measures the percentage of predictions for which the predicted and actual coordinates belong to the same spatial grid cell.

$$
\text{Grid Accuracy}=
\frac{\text{Number of correct grid predictions}}
{\text{Total number of predictions}}
\times 100
$$

The evaluation uses seven spatial resolutions:

| Grid Resolution |
| :--- |
| 100 × 100 m² |
| 200 × 200 m² |
| 500 × 500 m² |
| 1,000 × 1,000 m² |
| 2,000 × 2,000 m² |
| 5,000 × 5,000 m² |
| 10,000 × 10,000 m² |

Grid accuracy and geographical prediction error measure different aspects of prediction performance. Same-cell accuracy should not be interpreted as accuracy within a fixed geographical distance threshold.

---

## Run the Project

The repository contains Jupyter notebooks for training the continual learning models and regenerating the report's figures and statistical tables.

| Goal | Resource |
| :--- | :--- |
| Train Experience Replay | [ER.ipynb](ER/ER.ipynb) |
| Train Standard and Online EWC | [EWC.ipynb](EWC/EWC.ipynb) |
| Train Synaptic Intelligence | [SI.ipynb](SI/SI.ipynb) |
| Train Knowledge Distillation | [KD.ipynb](KD/KD.ipynb) |
| Train Progressive Neural Networks | [PNN.ipynb](PNN/PNN.ipynb) |
| Regenerate figures and statistical tables | [Report_Plots.ipynb](RESULTS/Report_Plots.ipynb) |
| Review existing results | [Final_Report_Plots/](RESULTS/Final_Report_Plots/) |
| Read the complete study | [Final Report.docx](Final%20Report.docx) |

### 1. Prepare the Environment

Clone this repository and create a Python environment with the required packages.

For example:

```bash
python -m pip install jupyter tensorflow numpy pandas scikit-learn pyproj joblib
```

The experimental notebooks use the following dependencies:

| Package | Purpose |
| :--- | :--- |
| Jupyter | Notebook execution |
| TensorFlow | Neural network training |
| NumPy | Numerical computation |
| pandas | Data processing |
| scikit-learn | Data preprocessing and evaluation |
| pyproj | Geographical coordinate projection |
| joblib | Object serialization |

> [!NOTE]
> The repository does not provide a pinned Python environment. Review the notebook imports and verify TensorFlow and GPU compatibility for your system before running the experiments.

### 2. Prepare the Dataset

Extract [DATA.zip](DATA.zip), or prepare the full processed dataset in the directory layout expected by the notebooks.

Locate the directory containing:

```text
Task_Summary.csv
```

and the task data referenced by that file.

Update the data-path setting in each experiment notebook to point to the appropriate directory.

The ER notebook checks for exactly 33 users and 165 user-task records. Missing or reduced inputs may cause its assertions to fail or change the experimental results.

### 3. Configure the Experiment

Open the desired method notebook in Jupyter.

Before execution, review the following settings:

- Input data paths
- Output directory paths
- GPU selection
- Model hyperparameters
- Continual learning hyperparameters
- Resume settings

The original paths and hardware settings reflect the environment used during the study.

In particular, the ER notebook contains:

```python
GPU_ID = "2"
```

It expects exactly one visible GPU. Select an appropriate device for your system, or adapt and validate the GPU check before attempting CPU execution.

### 4. Train the Models

Run the notebook cells sequentially.

Each method includes its own sequential baseline and saves experimental outputs to its corresponding `*_RESULTS` directory.

| Method | Output Directory |
| :--- | :--- |
| ER | [ER/ER_RESULTS/](ER/ER_RESULTS/) |
| EWC | [EWC/EWC_RESULTS/](EWC/EWC_RESULTS/) |
| SI | [SI/SI_RESULTS/](SI/SI_RESULTS/) |
| KD | [KD/KD_RESULTS/](KD/KD_RESULTS/) |
| PNN | [PNN/PNN_RESULTS/](PNN/PNN_RESULTS/) |

> [!CAUTION]
> Back up existing experimental outputs before rerunning the notebooks. Inspect the resume settings to determine whether to continue an existing experiment or start a fresh run.

---

## Regenerate Report Figures

The report figures and statistical tables can be regenerated directly from existing experimental result CSVs.

**Model retraining and raw GPS data are not required for this step.**

### 1. Install Analysis Dependencies

```bash
python -m pip install numpy pandas scipy matplotlib
```

### 2. Open the Plotting Notebook

Start Jupyter in the `RESULTS/` directory and open:

[RESULTS/Report_Plots.ipynb](RESULTS/Report_Plots.ipynb)

### 3. Review the Input Results

The plotting notebook searches the five method result directories, including nested folders.

Combined result exports take precedence over separate stage or user files.

For consistent comparisons, retain one matched experimental run per method. Alternatively, use the notebook's `OVERRIDE` dictionary to select specific combined result exports.

### 4. Generate the Outputs

Run all cells in the plotting notebook.

The generated figures and derived statistical tables are saved in:

[RESULTS/Final_Report_Plots/](RESULTS/Final_Report_Plots/)

### Result Files

| File | Contents |
| :--- | :--- |
| `All_Users_All_Stages_Grid_Accuracy.csv` | Combined records containing training stage, test task, sample count, geographical error, and grid accuracies. |
| `M5_per_user.csv` | Pooled final-stage evaluation records for individual users. |
| `summary.csv` | Descriptive statistics for the evaluated configurations. |
| `lambda_sweep.csv` | Results for nonzero hyperparameter configurations. |
| `paired_tests.csv` | User-matched statistical comparisons. |

---

## Interpreting the Evidence

The statistical analysis compares methods using matched observations from the same 33 users.

Eleven method pairs across eight evaluation metrics produce **88 paired comparisons** in the primary Holm correction.

The separate **Holm 96** column includes the additional direct comparison between Standard EWC and Online EWC at each metric.

For geographical error, improvement is calculated as the reference method's error minus the compared method's error. For grid accuracy, improvement is calculated as the compared method's accuracy minus the reference method's accuracy, expressed in percentage points.

Positive improvement therefore favors the compared method.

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

The final comparison uses the following selected nonzero hyperparameter configurations:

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

For detailed statistical methodology, sensitivity analyses, and complete results, refer to the [Final Report](Final%20Report.docx).

---

## Dataset

### Microsoft GeoLife GPS Trajectory Dataset

The study uses GPS trajectories collected through Microsoft Research Asia's GeoLife project.

From the original 182 users, 33 users were selected for experimental evaluation.

$$
\text{Selected Users}=\frac{33}{182}\times100=18.13\%
$$

Each selected user is treated as an independent experimental dataset.

Official resources:

- [Microsoft GeoLife Dataset Download](https://www.microsoft.com/en-us/download/details.aspx?id=52367)
- [Microsoft GeoLife GPS Trajectory Dataset User Guide](https://www.microsoft.com/en-us/research/publication/geolife-gps-trajectory-dataset-user-guide/)

Consult the original documentation and applicable dataset terms when obtaining or using the data.

### Packaged Dataset

The repository includes a reduced dataset:

[DATA.zip](DATA.zip)

> [!WARNING]
> Some data points were removed to accommodate the repository's file-size limit. The packaged archive should not be assumed to reproduce the full study dataset or the reported numerical results exactly.

The original raw dataset alone does not necessarily recreate the exact preprocessed trajectory splits used in the study.

Missing or reduced inputs may affect training, evaluation, and notebook assertions.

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

### Experimental Notebooks

| Path | Contents |
| :--- | :--- |
| [ER/ER.ipynb](ER/ER.ipynb) | Sequential baseline and Experience Replay. |
| [EWC/EWC.ipynb](EWC/EWC.ipynb) | Sequential baseline, Standard EWC, and Online EWC. |
| [SI/SI.ipynb](SI/SI.ipynb) | Sequential baseline and Synaptic Intelligence. |
| [KD/KD.ipynb](KD/KD.ipynb) | Sequential baseline and Knowledge Distillation. |
| [PNN/PNN.ipynb](PNN/PNN.ipynb) | Sequential baseline and Progressive Neural Networks. |
| [RESULTS/Report_Plots.ipynb](RESULTS/Report_Plots.ipynb) | Result aggregation, statistical analysis, and figure generation. |
| [RESULTS/Final_Report_Plots/](RESULTS/Final_Report_Plots/) | Generated report figures and derived statistical tables. |
| [DATA.zip](DATA.zip) | Packaged, reduced experimental dataset. |
| [Final Report.docx](Final%20Report.docx) | Complete master's project report. |

---

## Limitations and Reproducibility

The following considerations are important when interpreting or reproducing the experimental results.

| Consideration | Limitation |
| :--- | :--- |
| Dataset completeness | The packaged dataset contains fewer data points than the original experimental dataset. |
| Data preparation | The raw GeoLife download does not necessarily reproduce the exact preprocessed splits. |
| Software environment | Dependency versions are not pinned. |
| Hardware | GPU selection and hardware checks reflect the original experimental environment. |
| Configuration | Data paths, output paths, and resume settings may require modification. |
| Coordinate scaling | The scaler uses training partitions from future tasks, limiting strictly online interpretation. |
| Hyperparameter selection | Selected configurations were informed by observed test performance. |
| Statistical inference | Paired statistical comparisons are exploratory. |
| Replay training volume | The additional training volume introduced by replay was not isolated as a separate experimental factor. |
| Spatial accuracy | Coarse grid accuracy does not necessarily imply low geographical prediction error. |
| User variability | Aggregate means may conceal substantial differences between individual users. |
| Generalization | No cross-user transfer was evaluated. |
| Sensitivity analysis | Users 017 and 167 were excluded in a separate analysis without retuning hyperparameters. |

Different datasets, paths, computational environments, or experimental settings may produce different results.

The repository provides the experimental implementations and existing study outputs. Exact numerical reproduction should not be assumed when using the reduced dataset or a different computational environment.

---

## Final Report

### A Comparative Study of Continual Learning for GPS Trajectory Prediction

**Author:** Saneeth Sunkari  
**Degree:** Master of Science in Data Science  
**Institution:** University of Massachusetts Dartmouth  
**Supervisor:** Prof. Debarun Das  
**Completed:** December 2026

The report presents the research methodology, data preparation, LSTM architecture, continual learning algorithms, experimental evaluation, hyperparameter comparisons, statistical analysis, and study limitations.

**[Read or download the complete Final Report (DOCX)](Final%20Report.docx)**

---

## Attribution

GPS trajectories originate from Microsoft Research Asia's GeoLife project. Consult the accompanying dataset documentation for applicable terms and citations.

References for the continual learning algorithms, LSTM architecture, and statistical methods are included in the final project report.

**Dataset:** [Microsoft GeoLife GPS Trajectory Dataset](https://www.microsoft.com/en-us/research/publication/geolife-gps-trajectory-dataset-user-guide/)

**Project:** [A Comparative Study of Continual Learning for GPS Trajectory Prediction](Final%20Report.docx)

---

*Continual Learning · Deep Learning · GPS Trajectory Prediction · LSTM · Catastrophic Forgetting · Spatiotemporal Data Analysis*

[Back to Top](#continual-learning-for-gps-trajectory-prediction)

<!--
README maintenance note:
This README retains the original notebook-based repository structure and
installation commands. Additional numerical and methodological details are
taken from the supplied project description. The repository files and
relative links have not been independently verified. The Final Report link
assumes that Final Report.docx is located in the repository root.
-->
