# GraphHealthRisk-Research 🏥

### Graph Neural Networks | Healthcare Risk Prediction | Uncertainty Quantification

\<p align="center">   \<img src="[https://img.shields.io/badge/Python-3.10%2B-blue?logo=python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)" />   \<img src="[https://img.shields.io/badge/Framework-PyTorch%20Geometric-red](https://img.shields.io/badge/Framework-PyTorch%20Geometric-red)" />   \<img src="[https://img.shields.io/badge/Domain-Healthcare%20AI-purple](https://img.shields.io/badge/Domain-Healthcare%20AI-purple)" />   \<img src="[https://img.shields.io/badge/Focus-Graph%20Learning-green](https://img.shields.io/badge/Focus-Graph%20Learning-green)" /> \</p>

---

## About the Project

GraphHealthRisk-Research is an independent research project exploring graph-based machine learning for healthcare risk prediction and uncertainty quantification.

Traditional machine learning approaches generally represent patients as independent feature vectors. However, healthcare data may contain relationships between patients, clinical characteristics, conditions, and other relevant entities.

Graph Neural Networks (GNNs) provide a framework for representing these relationships and learning from both individual features and graph structure.

This project investigates whether graph-based representations can improve healthcare risk prediction and how uncertainty estimation can help assess the reliability of model outputs.

The project uses PyTorch Geometric as its primary graph learning framework.

## Research Motivation

Healthcare prediction systems operate in complex and uncertain environments.

A model may produce a risk score, but the reliability of that prediction can vary depending on data quality, patient characteristics, and the distribution of the training data.

This project explores three complementary research questions:

1. Can relationships between similar patient profiles provide useful information for risk prediction?
2. Can Graph Neural Networks capture patterns that conventional machine learning models overlook?
3. How can uncertainty estimates help identify predictions that require additional scrutiny?

Potential research applications include:

- Disease risk prediction.
- Patient similarity analysis.
- Clinical risk stratification.
- Graph-based representation learning.
- Uncertainty-aware healthcare analytics.
- Reliable machine learning in healthcare.

## Research Architecture

```mermaid
flowchart TD
    A["Healthcare Dataset"] --> B["Data Preprocessing"]
    B --> C["Patient Feature Representation"]
    C --> D["Patient Similarity Calculation"]
    D --> E["Graph Construction"]
    E --> F["Graph Neural Network"]
    F --> G["Patient Risk Prediction"]
    F --> H["Uncertainty Estimation"]
    G --> I["Model Evaluation"]
    H --> I
    I --> J["Reliability Analysis"]
```

## Graph Representation

A graph can be represented as:

[
G=(V,E,X)
]

Where:

- (V): Set of patient nodes.
- (E): Relationships between patient nodes.
- (X): Patient feature matrix.

Each patient is represented as a node. Edges connect patients whose feature profiles satisfy a defined similarity criterion.

For example, a k-nearest-neighbour graph can connect each patient to the most similar patient profiles.

The graph structure allows the model to learn from individual patient features as well as information aggregated from neighbouring nodes.

## Research Objectives

- Investigate graph-based representations of healthcare data.
- Develop Graph Neural Network models for risk prediction.
- Compare graph-based approaches with conventional machine learning.
- Explore patient similarity and neighbourhood aggregation.
- Investigate uncertainty estimation using Monte Carlo Dropout.
- Evaluate predictive performance and reliability.
- Study the limitations of graph construction and potential information leakage.

## Technology Stack

| Technology        | Purpose                           |
| ----------------- | --------------------------------- |
| Python            | Primary programming language      |
| PyTorch           | Deep learning framework           |
| PyTorch Geometric | Graph Neural Networks             |
| NetworkX          | Graph construction and analysis   |
| NumPy             | Numerical computation             |
| Pandas            | Data manipulation                 |
| Scikit-learn      | Baseline models and preprocessing |
| Matplotlib        | Data visualization                |
| Jupyter           | Experimental analysis             |

## Installation

Clone the repository:

```bash
git clone https://github.com/yash123-vis/GraphHealthRisk-Research.git
cd GraphHealthRisk-Research
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Install the general dependencies:

```bash
pip install numpy pandas scikit-learn matplotlib networkx jupyter
```

Install PyTorch and PyTorch Geometric using the official installation instructions appropriate for your operating system and PyTorch version.

Official resources:

- [https://pytorch.org/](https://pytorch.org/)
- [https://pytorch-geometric.readthedocs.io/](https://pytorch-geometric.readthedocs.io/)

## Graph Neural Network Approach

The initial model architecture will investigate Graph Convolutional Networks (GCNs).

A GCN updates node representations by aggregating information from neighbouring nodes.

A simplified graph convolution operation is:

\sigma\left(
\hat D^{-1/2}\hat A\hat D^{-1/2}
H^{(l)}W^{(l)}
\right)
]

Where:

- (\hat A): Adjacency matrix with self-connections.
- (\hat D): Degree matrix.
- (H^{(l)}): Node representations at layer (l).
- (W^{(l)}): Trainable parameters.
- (\sigma): Activation function.

The resulting node representations can be used for downstream patient-level classification.

## Uncertainty Quantification

A central component of this project is estimating uncertainty in predicted healthcare risks.

The initial approach will investigate **Monte Carlo Dropout**.

Instead of disabling dropout during inference, dropout remains active across multiple forward passes.

For an observation (x), the model generates predictions:

[
p_1(y\mid x),p_2(y\mid x),\ldots,p_T(y\mid x)
]

The mean predicted probability is:

[
\bar p(y\mid x)=
\frac{1}{T}\sum\_{t=1}^{T}p_t(y\mid x)
]

Prediction variability can be estimated using:

[
U(x)=
\frac{1}{T}\sum\_{t=1}^{T}
\left(p_t(y\mid x)-\bar p(y\mid x)\right)^2
]

Higher predictive variance indicates greater variation across stochastic model predictions.

This is an approximate uncertainty measure, not automatically a calibrated probability of model error.

## Experimental Design

The project will investigate the following experiments.

### Experiment 1: Patient Similarity Graph Construction

- Preprocess patient-level features.
- Normalize numerical variables.
- Construct a k-nearest-neighbour graph.
- Investigate different similarity measures.
- Analyse graph density and connectivity.

### Experiment 2: Graph Neural Network Risk Prediction

- Implement a Graph Convolutional Network.
- Train the model for patient-level risk classification.
- Evaluate classification performance.
- Investigate the effect of graph neighbourhood size.

### Experiment 3: Conventional ML versus GNN

Compare graph-based learning with conventional approaches.

Candidate baseline models:

- Logistic Regression.
- Random Forest.
- XGBoost.
- Multilayer Perceptron.

### Experiment 4: Uncertainty Estimation

- Apply Monte Carlo Dropout.
- Generate multiple stochastic predictions.
- Estimate predictive variance.
- Identify observations with higher prediction variability.

### Experiment 5: Model Reliability Analysis

Investigate:

- Calibration.
- ROC-AUC.
- Precision and Recall.
- F1-score.
- Brier Score.
- Predictive uncertainty.
- Performance across different patient subgroups.

## Evaluation Metrics

| Metric              | Purpose                                                            |
| ------------------- | ------------------------------------------------------------------ |
| Accuracy            | Overall classification correctness                                 |
| Precision           | Proportion of positive predictions that are correct                |
| Recall              | Ability to identify positive cases                                 |
| F1-score            | Balance between precision and recall                               |
| ROC-AUC             | Ranking ability across classification thresholds                   |
| Brier Score         | Quality of probabilistic predictions                               |
| Calibration         | Agreement between predicted probabilities and observed frequencies |
| Predictive Variance | Variability across stochastic predictions                          |

## Important Experimental Considerations

Healthcare datasets require particular care.

- Use only appropriately licensed and ethically accessible datasets.
- Avoid publishing personally identifiable patient information.
- Split observations carefully to avoid patient-level leakage.
- Ensure that graph construction does not introduce test-label information into training.
- Compare against non-graph baselines.
- Evaluate subgroup performance and calibration.
- Do not interpret model predictions as clinical diagnoses.

The project is intended for research and educational purposes, not clinical decision-making.

## Planned Repository Structure

```text
GraphHealthRisk-Research/
│
├── data/
│   └── README.md
│
├── experiments/
│   ├── graph_construction.py
│   ├── gcn_model.py
│   ├── baseline_models.py
│   └── uncertainty_estimation.py
│
├── notebooks/
│   ├── exploratory_data_analysis.ipynb
│   ├── patient_similarity_graph.ipynb
│   └── model_evaluation.ipynb
│
├── results/
│
├── images/
│
├── README.md
└── requirements.txt
```

