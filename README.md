# Beauty & Wellness Data Science Internship

A Data Science with Python internship project focused on analyzing beauty and wellness product data, understanding customer behavior, and building predictive machine learning models.

## About the Project

This project uses the **Nykaa Product Review Dataset** to explore beauty product information and customer ratings. It follows a step-by-step data science workflow, from problem identification and data collection to cleaning, exploratory data analysis, feature engineering, and predictive modeling.

## Project Objectives

- Understand trends in the Beauty & Wellness domain.
- Collect and analyze product-related data.
- Clean and preprocess raw datasets.
- Perform Exploratory Data Analysis (EDA).
- Apply feature engineering techniques.
- Train and evaluate machine learning models.
- Predict beauty product ratings using available product features.

## Weekly Progress

| Week | Task | Status |
|---|---|---|
| Week 1 | Problem Definition | Completed |
| Week 2 | Data Identification & Sourcing | Completed |
| Week 3 | Data Cleaning & Preprocessing | Completed |
| Week 4 | Exploratory Data Analysis & Feature Engineering | Completed |
| Week 5 | Predictive Modeling & Algorithm Selection | Completed |

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Jupyter Notebook
- Git & GitHub

## Project Structure

```text
Beauty-Wellness-Data-Science-Internship/
│
├── Dataset/
│   ├── Nykaa_Product_Review.csv
│   ├── cleaned_nykaa_products.csv
│   ├── News_Category_Dataset_v3.json
│   └── model_evaluation_results.csv
│
├── Doc/
│   ├── Week_2_Data_Identification_Sourcing_Strategy_Kunal_Shakya.docx
│   ├── Week_3_Data_Cleaning_Preprocessing_Pipeline_Kunal_Shakya.docx
│   └── Week_5_Predictive_Modeling_Algorithm_Selection_Kunal_Shakya.docx
│
├── cleaning/
│   ├── __init__.py
│   ├── load_data.py
│   ├── missing_values.py
│   ├── duplicate_removal.py
│   ├── numeric_conversion.py
│   ├── normalization.py
│   └── ...
│
├── modeling/
│   ├── __init__.py
│   ├── data_preparation.py
│   ├── linear_regression.py
│   ├── decision_tree.py
│   ├── model_evaluation.py
│   └── train_models.py
│
├── main.py
└── README.md
```

## Machine Learning Implementation

### Business Problem

**Predicting Beauty Product Ratings Using Product Features and Customer Review Data.**

The target variable is `Product Rating`.

Selected input features:

- Product Price
- Product Reviews Count
- Product Category

### Models Implemented

1. **Linear Regression** – Used as a baseline regression algorithm to predict product ratings.
2. **Decision Tree Regression** – Used to capture non-linear relationships between product features and ratings.

### Model Evaluation

Models were evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

The current test results show that both models have limited predictive performance. Further improvements may require additional product features, hyperparameter tuning, and cross-validation.

## How to Run

### 1. Clone the Repository

```bash
git clone https://github.com/KunalShakywar/Beauty-Wellness-Data-Science-Internship.git
```

### 2. Enter the Project Directory

```bash
cd Beauty-Wellness-Data-Science-Internship
```

### 3. Create a Virtual Environment

```bash
python -m venv myenv
```

Activate it on Linux:

```bash
source myenv/bin/activate
```

### 4. Install Dependencies

```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
```

### 5. Run the Data Cleaning Pipeline

```bash
python main.py
```

### 6. Run Predictive Modeling

```bash
python -m modeling.train_models
```

## Learning Outcomes

Through this internship project, I gained practical experience in:

- Data collection and preprocessing.
- Handling missing values and duplicate records.
- Data analysis and visualization.
- Feature engineering.
- Regression model implementation.
- Model evaluation and comparison.
- Organizing Python projects into reusable modules.

## Author

**Kunal Shakya**

Data Science with Python Intern

GitHub: [@KunalShakywar](https://github.com/KunalShakywar)

---

*This project was developed as part of a Data Science with Python internship in the Beauty & Wellness domain.*
