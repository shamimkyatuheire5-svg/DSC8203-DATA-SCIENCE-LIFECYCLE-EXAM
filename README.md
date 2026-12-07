Here is the complete `README.md` file for your GitHub repository. 

Copy and paste the markdown below into a file named `README.md` in the root folder of your project.

---

# 🎓 Predicting and Explaining School Dropout in Uganda

## 📌 Project Description
This repository contains the complete Data Science Lifecycle project for the **DSC8203 (Data Science Lifecycle)** course at Uganda Christian University. 

Using the **Uganda National Household Survey (UNHS) 2023/2024**, this project investigates the socio-economic, geographic, and health drivers of early school leaving among youth. It applies the full **CRISP-DM framework**: data acquisition, cleaning, exploratory data analysis (EDA), statistical modelling (Logistic Regression), Machine Learning (Random Forest, Gradient Boosting), Natural Language Processing (NLP), and the deployment of a decision-support prototype.

*   **Stakeholder:** Ministry of Education and Sports (MoES) & District Education Officers.
*   **Goal:** Provide an evidence-based risk-scoring tool to target capitation grants, school feeding programs, and bursaries toward the highest-risk households.
*   **SDG Alignment:** SDG 4 (Quality Education) and Uganda's NDP III (Human Capital Development).

## 📂 Repository Structure
```text
├── data/                   # Folder containing processed datasets
│   ├── B40082_A12345_raw.csv
│   ├── B40082_A12345_clean.csv
│   └── B40082_A12345_text.csv
├── models/                 # Saved model artifacts (.pkl)
│   ├── B40082_A12345_Stat_model.pkl
│   ├── B40082_A12345_ML_model.pkl
│   └── B40082_A12345_recommended_model.pkl
├── notebooks/              # Executed Jupyter Notebooks
│   ├── Part_A_Data_Acquisition_EDA.ipynb
│   ├── Part_B_Statistical_ML_Modelling.ipynb
│   └── Part_C_NLP_Integration.ipynb
├── app.py                  # Streamlit Decision-Support Prototype
├── requirements.txt        # Python dependencies
├── README.md               # Project documentation (this file)
└── Report_and_Slides/      # PDF Report and PowerPoint Presentation
```
python scripts/01_data_collection_preprocessing.py
python scripts/02_model_training_evaluation.py
python scripts/03_nlp_clustering.py

## 💻 Software Environment
To ensure reproducibility, the project was developed using the following environment:
*   **OS:** Windows 11
*   **Python:** Version 3.10+ (or 3.11)
*   **IDE:** Jupyter Notebook / VS Code
*   **Key Libraries:** `pandas`, `numpy`, `scipy`, `statsmodels`, `scikit-learn`, `seaborn`, `matplotlib`, `nltk`, `joblib`, `streamlit`.

## 🎲 Random Seeds
To guarantee that the results (train-test splits, ML tuning, and clustering) are entirely reproducible, a global random seed is strictly enforced throughout the codebase:
```python
SEED = 42
np.random.seed(SEED)
```

## 📊 Data Sources and Collection Dates
*   **Structured Data:** Uganda Bureau of Statistics (UBOS), Uganda National Household Survey (UNHS) 2023/2024 (UGA-UBOS-UNHS-2023-v01). 
    *   *Source:* UBOS Microdata Catalog.
    *   *Access Date:* November 2026.
    *   *Ethics:* Primary household IDs (`hhid`) were hashed to ensure data minimisation and de-identification in compliance with the Uganda Data Protection and Privacy Act (2019).
*   **Text Data (NLP):** 97 open-ended responses from the UNHS `E09b` (Reason for leaving school), supplemented with 250 publicly available education news/policy articles scraped from Ugandan news outlets and MoES press releases.
    *   *Access Date:* November 2026.
    *   *Total Documents:* 347.

## ⚙️ Setup Instructions
Follow these steps to run the project locally:

**1. Clone the repository:**
```bash
git clone https://github.com/shamimkyatuheire5-svg/DSC8203-DATA-SCIENCE-LIFECYCLE-EXAM
cd DSC8203-DATA-SCIENCE-LIFECYCLE-EXAM
```

**2. Create and activate a virtual environment:**
```bash
# Windows
python -m venv myenv
myenv\Scripts\activate

# Mac/Linux
python3 -m venv myenv
source myenv/bin/activate
```

**3. Install dependencies:**
```bash
pip install -r requirements.txt
```

**4. Download NLTK data (required for NLP):**
```python
import nltk
nltk.download('wordnet')
nltk.download('omw-1.4')
```

**5. Run the Streamlit App:**
```bash
streamlit run app.py
```

## ⚠️ Data Privacy Notice
In strict compliance with the exam guidelines and UBOS data licensing agreements:
*   **No raw `.dta` files are uploaded** to this public repository.
*   **No personally identifiable information (PII)** (names, GPS, phone numbers) is present in the `.csv` files. 
*   **No API keys or credentials** are committed to this repository.

---
*Developed for the Advent 2026 Semester Examination | Department of Computing & Technology | Uganda Christian University.*
