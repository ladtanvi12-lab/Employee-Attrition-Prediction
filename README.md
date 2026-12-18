# Employee-Attrition-Prediction
An end-to-end Machine Learning and Streamlit web application that analyzes employee data and predicts the likelihood of employee attrition (whether an employee may leave the organization).

The application provides interactive HR analytics dashboards, individual and bulk predictions, model comparison, performance evaluation, and feature importance analysis.

## Project Overview

Employee attrition is a major challenge for organizations because employee turnover can increase recruitment costs, affect productivity, and impact business performance.

This project uses Machine Learning classification algorithms to analyze historical HR data and identify patterns associated with employee attrition.

The application helps explore workforce trends and estimate attrition risk based on employee-related information.

## Key Features

- **Executive Dashboard:** Displays employee statistics, attrition distribution, and HR insights.
- **Single Employee Prediction:** Predicts attrition risk for an individual employee.
- **Bulk Employee Prediction:** Upload a CSV file to generate predictions for multiple employees.
- **Model Comparison:** Compares different Machine Learning algorithms.
- **Model Evaluation:** Displays accuracy, precision, recall, F1-score, confusion matrix, and ROC-AUC.
- **Feature Importance:** Identifies features that influence model predictions using permutation importance.
- **Department Analytics:** Analyzes attrition across different departments.
- **Prediction History:** Maintains prediction results during the current application session.
- **Downloadable Reports:** Exports bulk prediction results as CSV files.
- **Adjustable Prediction Threshold:** Allows users to change the classification threshold.

## Machine Learning Algorithms

The application compares four classification algorithms:

1. Random Forest Classifier
2. Extra Trees Classifier
3. Decision Tree Classifier
4. Logistic Regression

**Primary prediction model:** Random Forest Classifier.

### Data Preprocessing

- Handling missing values using imputation.
- Encoding categorical variables using One-Hot Encoding.
- Scaling numerical features using StandardScaler.
- Removing unnecessary columns.
- Splitting the dataset into training and testing sets.
- Handling class imbalance through class-weight settings.

## Dataset

**Dataset:** IBM HR Analytics Employee Attrition & Performance

**File name:** `HR-Employee-Attrition.csv`

**Dataset information:**
- Total records: 1,470
- Total columns: 35
- Target variable: `Attrition`
- Target classes: `Yes` and `No`
- Attrition = Yes: 237 employees
- Attrition = No: 1,233 employees

The dataset contains employee information such as:

- Age
- Business Travel
- Department
- Distance From Home
- Education
- Job Role
- Job Satisfaction
- Monthly Income
- OverTime
- Work-Life Balance
- Years at Company
- Years in Current Role

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Machine Learning |
| Streamlit | Web application |
| Plotly | Interactive visualizations |
| Git & GitHub | Version control and project hosting |

## Project Structure

```text
HR_Employee_Attrition/
│
├── app.py
│
├── HR-Employee-Attrition.csv
│
├── requirements.txt
│
├── README.md
│
└── .gitignore
```

## Installation and Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/HR-Employee-Attrition-Prediction.git
```

### Step 2: Open the Project Folder

```bash
cd HR-Employee-Attrition-Prediction
```

### Step 3: Create a Virtual Environment (Recommended)

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### Step 4: Install Required Libraries

```bash
python -m pip install -r requirements.txt
```

### Step 5: Run the Streamlit Application

```bash
python -m streamlit run app.py
```

### Step 6: Open the Application

Open the local URL displayed in your terminal, usually:

```text
http://localhost:8501
```

## Requirements

Create a `requirements.txt` file containing:

```text
streamlit
pandas
numpy
scikit-learn
plotly
```

Use a compatible Python and package environment. Python 3.14 compatibility depends on the available package releases.

## Application Modules

| Module | Description |
|---|---|
| Executive Dashboard | Displays overall HR analytics |
| Single Employee Prediction | Predicts attrition for one employee |
| Bulk Employee Prediction | Predicts attrition from uploaded CSV data |
| Model Comparison | Compares four ML algorithms |
| Model Evaluation | Evaluates classification performance |
| Feature Importance | Shows influential model features |
| Department Analytics | Analyzes department-wise attrition |
| Prediction History | Displays previous session predictions |

## Model Evaluation Metrics

The application evaluates the models using:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC Score
- Confusion Matrix
- Classification Report

These metrics help evaluate the classification performance of the models.

## Future Enhancements

- Integrate SHAP for explainable AI.
- Add employee attrition risk segmentation.
- Implement hyperparameter tuning.
- Add cross-validation for more robust evaluation.
- Introduce model calibration.
- Add interactive HR reports and visualizations.
- Deploy the application on Streamlit Community Cloud.
- Improve fairness and bias evaluation across employee groups.

## How to Use

1. Launch the Streamlit application.
2. Explore the Executive Dashboard.
3. Select Single Employee Prediction to enter employee details.
4. Adjust the prediction threshold if required.
5. View the predicted attrition result and probability.
6. Use Bulk Employee Prediction to upload employee records.
7. Explore Model Comparison and Model Evaluation.
8. Download prediction reports when required.

## Important Disclaimer

This project is developed for educational, academic, and portfolio purposes.

Predictions are estimates generated from historical data and should not be treated as definitive conclusions about individual employees. The application should not be used as the sole basis for hiring, firing, promotion, or other employment decisions.
