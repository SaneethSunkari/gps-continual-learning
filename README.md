# Continual Learning for GPS Trajectory Prediction

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white) ![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)

Master's project by **Saneeth Sunkari**, University of Massachusetts Dartmouth, supervised by Prof. Debarun Das.

This project compares continual learning techniques for LSTM-based GPS trajectory prediction using Microsoft's GeoLife dataset. The original study evaluates 33 users across five sequential tasks, using 20 consecutive GPS observations to predict a location 20 steps beyond the input window.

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

## Repository

| Directory | Contents |
| :--- | :--- |
| [ER](ER/), [EWC](EWC/), [SI](SI/), [KD](KD/), [PNN](PNN/) | Multi-user training notebooks and results |
| [Single user](Single%20user/) | Single-user experiments and sample data |
| [RESULTS](RESULTS/) | Analysis notebook, statistical tables and figures |
| [DATA.zip](DATA.zip) | Reduced processed dataset |
| [Final Report](Final%20Report.docx) | Complete methodology and research findings |

## Quick start: test with User 153

Clone the repository and install the dependencies.

```bash
git clone https://github.com/SaneethSunkari/gps-continual-learning.git
cd gps-continual-learning
python -m venv .venv
source .venv/bin/activate
pip install jupyter tensorflow numpy pandas scikit-learn pyproj joblib scipy matplotlib
unzip 'Single user/USER_153.zip' -d 'Single user'
jupyter notebook
```

Choose a single-user notebook:

- [Experience Replay](Single%20user/ER/ER.ipynb)
- [Standard and Online EWC](Single%20user/EWC/EWC.ipynb)
- [Synaptic Intelligence](Single%20user/SI/SI.ipynb)
- [Knowledge Distillation](Single%20user/KD/KD.ipynb)
- [Progressive Neural Networks](Single%20user/PNN/PNN.ipynb)

Set `DATA_DIR = Path('../USER_153')` in the configuration cell when running from the method's directory, or use the absolute path to the extracted dataset. Restart the kernel and run all cells. Each notebook evaluates previously learned tasks after each training stage to measure knowledge retention.

## Reproducibility

The results above use the original 33-user dataset. The public dataset is a reduced subset for running smaller experiments. To reproduce the original figures and statistical comparisons from archived results, open [Report_Plots.ipynb](RESULTS/Report_Plots.ipynb).

The hyperparameter-selected statistical comparisons are exploratory. See the [final report](Final%20Report.docx) for experimental settings, limitations, and references.

Dataset source: [Microsoft GeoLife GPS Trajectory Dataset](https://www.microsoft.com/en-us/download/details.aspx?id=52367).
