# Titanic Dataset - Advanced EDA & Feature Engineering

## Project Overview

This project was completed as part of the DecodeLabs Data Science Industrial Training Program (Week 1).

The objective of this project is to transform raw Titanic passenger data into a clean, machine-learning-ready dataset through Exploratory Data Analysis (EDA), missing value treatment, outlier handling, feature engineering, encoding, and data visualization.

---

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-Learn

---

## Dataset

The Titanic dataset contains passenger information such as:

* Passenger ID
* Passenger Class (Pclass)
* Name
* Sex
* Age
* Number of Siblings/Spouses (SibSp)
* Number of Parents/Children (Parch)
* Fare
* Cabin
* Embarked Port
* Survival Status

---

## Tasks Performed

### 1. Data Exploration

* Loaded the dataset using Pandas
* Examined dataset structure
* Identified missing values
* Generated descriptive statistics

### 2. Missing Value Treatment

* Age column filled using Median Imputation
* Embarked column filled using Mode Imputation
* Cabin column removed due to excessive missing values

### 3. Outlier Detection and Treatment

* Detected outliers using the Interquartile Range (IQR) method
* Calculated lower and upper bounds
* Applied Winsorization (capping) to extreme Fare values

### 4. Feature Engineering

Created three new features:

#### FamilySize

FamilySize = SibSp + Parch + 1

#### IsAlone

* 1 = Passenger is travelling alone
* 0 = Passenger is travelling with family

#### FarePerPerson

FarePerPerson = Fare / FamilySize

### 5. One-Hot Encoding

Applied one-hot encoding to:

* Sex
* Embarked

to convert categorical data into numerical format.

### 6. Correlation Analysis

Analyzed relationships between features using a correlation matrix.

Key findings:

* Fare positively correlates with Survival.
* FarePerPerson positively correlates with Survival.
* Pclass negatively correlates with Survival.
* Male passengers had lower survival rates than female passengers.

---

## Visualizations

### Age Distribution

![Age Distribution](Screenshots/Age_Distribution.png)

### Fare Boxplot

![Fare Boxplot](Screenshots/Boxplot_of_fare.png)

### Correlation Heatmap

![Correlation Heatmap](Screenshots/correaltion_heatmap.png)

### Fare Distribution After Outlier Treatment

![Fare Distribution](Screenshots/Fare_after_Outliers_treatment.png)

### Survival Count

![Survival Count](Screenshots/Survival_Count.png)

---

## Project Structure

```text
Titanic-EDA-Feature-Engineering/
│
├── Titanic.csv
├── Titanic_Project1.py
├── cleaned_titanic.csv
├── requirements.txt
├── README.md
└── Screenshots/
```

## Output

* Cleaned Titanic Dataset
* Data Visualizations
* Correlation Analysis
* Feature Engineered Dataset

---

## Learning Outcomes

Through this project, I learned:

* Exploratory Data Analysis (EDA)
* Missing Value Imputation
* Outlier Detection using IQR
* Winsorization
* Feature Engineering
* One-Hot Encoding
* Correlation Analysis
* Data Visualization
* Data Cleaning for Machine Learning

---

## Conclusion

The Titanic dataset was successfully cleaned and transformed into a structured dataset ready for machine learning applications. Missing values were handled, outliers were treated, categorical variables were encoded, and new predictive features were engineered to improve data quality and analytical insights.
