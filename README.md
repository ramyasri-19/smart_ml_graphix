# Smart ML Graphix 🚀
### An Interactive Platform for Data Analytics, Machine Learning & Anomaly Detection

Smart ML Graphix is a Python-based interactive analytics platform built with Streamlit that simplifies the journey from raw data to machine-learning experimentation. It brings together data preprocessing, exploratory data analysis (EDA), interactive visualizations, model training, hyperparameter tuning, and anomaly detection in a single application.


---

## ✨ Key Features

### 📂 1. Data Loading
- Load datasets for interactive analysis.
- Explore dataset structure, columns, and data types.
- Inspect data before preprocessing and modeling.

### 🧹 2. Data Preprocessing
- Explore and prepare datasets for analysis.
- Handle missing values and prepare features for modeling.
- Support data transformation workflows before model training.

### 📊 3. Exploratory Data Analysis & Visualization
- Perform univariate and bivariate analysis.
- Explore feature distributions and relationships.
- Generate interactive graphs to identify patterns, trends, and potential outliers.

### 🤖 4. Machine Learning
Experiment with multiple machine-learning approaches through an interactive interface.

- **Classification:** Predict categorical outcomes.
- **Regression:** Model continuous numerical outcomes.
- **Clustering:** Discover groups and patterns in unlabeled data.
- **Model evaluation:** Examine performance using appropriate evaluation metrics.

### ⚙️ 5. Hyperparameter Tuning
- Experiment with model configurations.
- Explore the impact of hyperparameters on model performance.
- Compare model results to support model selection.

### 🚨 6. Anomaly Detection
Explore unsupervised anomaly-detection techniques, including:

- Isolation Forest
- One-Class Support Vector Machine (One-Class SVM)
- Local Outlier Factor (LOF)

Use these techniques to investigate unusual observations and potential outliers in datasets.

### 📈 7. Anomaly Detection Tuning
- Experiment with anomaly-detection parameters.
- Explore how parameter changes affect detected anomalies.
- Support iterative experimentation with unsupervised models.

### 💾 8. Model Export
- Serialize trained models using Python's pickle mechanism.
- Download model artifacts for further experimentation in compatible Python environments.

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive web application |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computing |
| Scikit-learn | Machine-learning algorithms and evaluation |
| Plotly / visualization libraries | Interactive data visualization |
| Pickle | Model serialization |

*The exact libraries used for each feature are defined in the project's source code and dependency file.*

---

## 🏗️ Project Structure

```text
smart_ml_graphix/
│
├── app.py
├── Home.py
├── Load_Data.py
├── Preprocess.py
├── Univariant.py
├── Bivariant.py
├── Graphs.py
├── ML_Analysis.py
├── ML_Hyperparametertuning.py
├── Anomaly_Detection.py
├── Anomaly_Hyperparameter.py
├── requirements.txt
├── README.md
│
└── Other supporting application files
```

### Module Overview

| Module | Responsibility |
|---|---|
| `app.py` | Application entry point |
| `Home.py` | Home interface |
| `Load_Data.py` | Dataset loading |
| `Preprocess.py` | Data preprocessing |
| `Univariant.py` | Univariate analysis |
| `Bivariant.py` | Bivariate analysis |
| `Graphs.py` | Data visualization |
| `ML_Analysis.py` | Machine-learning experiments and evaluation |
| `ML_Hyperparametertuning.py` | Model hyperparameter tuning |
| `Anomaly_Detection.py` | Anomaly-detection experiments |
| `Anomaly_Hyperparameter.py` | Anomaly-detection parameter tuning |
| `requirements.txt` | Python dependencies |

---

## ⚡ Getting Started

Follow these steps to run Smart ML Graphix locally.

### Prerequisites

- Python installed on your system.
- Git installed on your system.
- A terminal or command prompt.

### 1. Clone the repository

```bash
git clone https://github.com/ramyasri-19/smart_ml_graphix.git
```

### 2. Navigate to the project directory

```bash
cd smart_ml_graphix
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

Activate the environment.

**Windows — PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

**Windows — Command Prompt:**

```cmd
venv\Scripts\activate.bat
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 4. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Launch the application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal by Streamlit.

> **Note:** The launch command and dependencies should be verified against the current repository before publishing this README.

---

## 🔄 Typical Workflow

```text
Load Dataset
     |
     v
Explore Dataset
     |
     v
Preprocess Data
     |
     v
Perform Exploratory Data Analysis
     |
     v
Select an Analysis Approach
     |
     +---------------------------+
     |             |             |
     v             v             v
Classification  Regression   Clustering
     |             |             |
     +-------------+-------------+
                   |
                   v
          Evaluate Model Results
                   |
                   v
           Tune Model Parameters

Separate workflow:
Load Dataset → Anomaly Detection → Inspect Detected Outliers
```

The exact steps available depend on the selected analysis module and dataset.

---

## 🎯 Use Cases

Smart ML Graphix can support experimentation and learning in areas such as:

- **Exploratory data analysis:** Understand feature distributions and relationships.
- **Predictive modeling:** Experiment with classification and regression problems.
- **Customer analytics:** Investigate customer data and discover patterns.
- **Outlier investigation:** Identify unusual records for further analysis.
- **Machine-learning education:** Explore model behavior and evaluation interactively.

These are potential applications of the platform, not claims of validated performance in specific business environments.

---


⭐ If you find this project useful, consider starring the repository and sharing feedback or suggestions for improvement.
