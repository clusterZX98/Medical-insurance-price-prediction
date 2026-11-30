# Medical-insurance-price-prediction
Machine Learning project for predicting medical insurance charges using regression algorithms, feature engineering, GridSearchCV, and XGBoost.
# Medical Insurance Price Prediction using Machine Learning

## Project Overview

This project focuses on predicting individual medical insurance charges using Machine Learning regression algorithms.

The model uses personal and health-related information, including age, BMI, number of children, and smoking status, to estimate medical insurance costs.

The project covers exploratory data analysis, data preprocessing, outlier treatment, feature importance analysis, model comparison, and hyperparameter tuning.

## Problem Statement

Medical insurance charges vary depending on several factors, such as age, BMI, smoking habits, and family circumstances.

The objective of this project is to develop a Machine Learning model that can estimate medical insurance charges based on these factors.

## Dataset

The project uses the Medical Cost Personal Dataset (`insurance.csv`).

**Dataset Information:**
- Total records: 1,338
- Total features: 7
- Target variable: `charges`
- Missing values: None
- Duplicate records detected: 1

### Features Description

| Feature | Description |
|---|---|
| age | Age of the individual |
| sex | Gender of the individual |
| bmi | Body Mass Index |
| children | Number of dependent children |
| smoker | Smoking status |
| region | Residential region |
| charges | Medical insurance charges (target variable) |

## Technologies Used

- Python
- Google Colab
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- Feature-engine
- Pickle

## Project Workflow

### 1. Data Collection and Exploration

- Loaded the insurance dataset using Pandas.
- Examined dataset dimensions and data types.
- Generated descriptive statistics.
- Checked missing values and duplicate records.
- Analysed categorical feature distributions.

### 2. Exploratory Data Analysis (EDA)

Performed visual analysis to understand relationships between insurance charges and different features.

Visualisations included:

- Distribution of gender, smoking status, and region.
- Average insurance charges across categorical features.
- Age vs insurance charges.
- BMI vs insurance charges.
- Correlation analysis using a heatmap.

### 3. Data Preprocessing

- Removed duplicate records.
- Identified potential outliers using boxplots.
- Applied the Interquartile Range (IQR) method to identify BMI outlier boundaries.
- Used ArbitraryOutlierCapper from Feature-engine to cap BMI values.
- Converted categorical variables into numerical representations.

Encoding applied:

- Male = 1, Female = 0
- Smoker (Yes) = 1, Non-smoker (No) = 0
- Region values were encoded numerically.

### 4. Feature Selection

Analysed feature importance using XGBoost.

The two most influential features identified were:

- Smoker
- BMI

Based on the feature importance analysis, the final model excluded `sex` and `region`.

The final model uses:

- Age
- BMI
- Children
- Smoker

### 5. Model Training

The dataset was divided into:

- Training data: 80%
- Testing data: 20%
- Random state: 42

Five regression algorithms were evaluated:

1. Linear Regression
2. Support Vector Regression (SVR)
3. Random Forest Regressor
4. Gradient Boosting Regressor
5. XGBoost Regressor

### 6. Hyperparameter Tuning

GridSearchCV was used to search for suitable hyperparameters for:

- Random Forest Regressor
- Gradient Boosting Regressor
- XGBoost Regressor

The tuning process used five-fold cross-validation and R² scoring.

### 7. Model Evaluation

Models were evaluated using the R² score and five-fold cross-validation.

| Model | Training R² | Testing R² | Cross-validation R² |
|---|---:|---:|---:|
| Linear Regression | 0.7298 | 0.8070 | 0.7472 |
| Support Vector Regression | -0.1015 | -0.1344 | -0.1037 |
| Random Forest (Tuned) | 0.9750 | 0.8837 | 0.8373 |
| Gradient Boosting (Tuned) | 0.8669 | 0.9015 | 0.8601 |
| XGBoost (Tuned) | 0.8625 | 0.8998 | 0.8612 |
| Final XGBoost Model | 0.8680 | 0.9021 | 0.8614 |

**Best Final Model: XGBoost Regressor**

The final XGBoost model achieved:

- Training R²: 0.8680
- Testing R²: 0.9021
- Cross-validation R²: 0.8614

These results indicate that the final model explains approximately 90.21% of the variation in insurance charges on the test dataset.

### 8. Model Saving

The final trained model was saved using Python's Pickle library.

Model filename:

`insurancemodelf.pkl`

This allows the trained model to be reused without training it again.

## Key Findings

- Smoking status has the highest feature importance in the final XGBoost feature analysis.
- BMI is another influential feature for predicting insurance charges.
- SVR performed poorly compared with the other regression algorithms.
- Random Forest achieved a high training score but showed a larger training-testing performance gap.
- Gradient Boosting and XGBoost achieved strong testing performance.
- The final XGBoost model achieved a testing R² score of approximately 0.9021.

## How to Run the Project

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the Project Folder

```bash
cd Medical-Insurance-Price-Prediction
```

### 3. Install Required Libraries

```bash
pip install numpy pandas matplotlib seaborn scikit-learn xgboost feature-engine
```

### 4. Open the Notebook

Open the `.ipynb` file using Jupyter Notebook or Google Colab.

### 5. Load the Dataset

Make sure `insurance.csv` is available and update the dataset path in the notebook.

### 6. Run All Cells

Execute the notebook cells sequentially to perform data analysis, preprocessing, model training, evaluation, and prediction.

## Future Improvements

- Experiment with additional regression algorithms.
- Perform more extensive hyperparameter optimisation.
- Evaluate models using MAE and RMSE.
- Improve feature engineering and feature selection.
- Build an interactive insurance cost prediction application using Streamlit.
- Deploy the trained model as an API.
- Test model performance on additional unseen datasets.

## Conclusion

This project demonstrates how Machine Learning regression algorithms can be used to estimate medical insurance charges.

By performing exploratory data analysis, preprocessing, feature selection, and hyperparameter tuning, multiple regression models were compared.

The final XGBoost model achieved a testing R² score of approximately 0.9021, demonstrating strong predictive performance on the test dataset.

The project provided practical experience in developing and evaluating a complete Machine Learning regression workflow.

---

**Project Type:** Machine Learning | Regression | Predictive Analytics

**Language:** Python

**Environment:** Google Colab
