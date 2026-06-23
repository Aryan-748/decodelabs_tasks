import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("Titanic.csv")
print(df.head()) # this is used to display first 5 rows

#for dataset shape 
print("--df.shape()--")
print(df.shape)

#to display the information about the dataset
print("--df.info()--")
print(df.info())

#to find the missing values 
print("--df.isnull().sum()--")
print(df.isnull().sum())

#to display the statistical summary
print("--df.describe()--")
print(df.describe())

# print(df.columns.tolist())

print("\nColumn Names:") # for all the columns names
print(df.columns.tolist())

print("\nMissing Values:") # for the missing values 
print(df.isnull().sum())

print("\nMissing Values Before Cleaning:") # will display the missing values before the data cleaning 
print(df.isnull().sum())

df["Age"] = df["Age"].fillna(df["Age"].median())

df["Embarked"] = df["Embarked"].fillna(
    df["Embarked"].mode()[0]
)
df.drop("Cabin", axis=1, inplace=True)
print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

# to visualize the outliers 
plt.figure(figsize=(8,5))
sns.boxplot(x=df["Fare"])
plt.title("Boxplot of Fare")
plt.show()

#IQR Calculations 
Q1 = df["Fare"].quantile(0.25)
Q3 = df["Fare"].quantile(0.75)

IQR = Q3 - Q1

print("Q1 =", Q1)
print("Q3 =", Q3)
print("IQR =", IQR)

#Calculating Boundaries 
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

print("Lower Bound =", lower_bound)
print("Upper Bound =", upper_bound)

#To count the number of Outliers
outliers = df[
    (df["Fare"] < lower_bound) |
    (df["Fare"] > upper_bound)
]

print("Number of Outliers:", len(outliers))

#Treating the outliers 
df["Fare"] = np.where(
    df["Fare"] > upper_bound,
    upper_bound,
    df["Fare"]
)

df["Fare"] = np.where(
    df["Fare"] < lower_bound,
    lower_bound,
    df["Fare"]
)
plt.figure(figsize=(8,5))
sns.boxplot(x=df["Fare"])
plt.title("Fare After Outlier Treatment")
plt.show()

#Feature Engineering 
#Feature 1 :Family Size
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1

#Feature 2 :IsAlone
df["IsAlone"] = np.where(df["FamilySize"] == 1, 1, 0)

#Feature 3:FareperPerson
df["FarePerPerson"] = df["Fare"] / df["FamilySize"]

#Verify  features
print(
    df[
        ["FamilySize",
         "IsAlone",
         "FarePerPerson"]
    ].head()
)

#suvival Count Graph
plt.figure(figsize=(6,4))
sns.countplot(x="Survived", data=df)
plt.title("Survival Distribution")
plt.show()

#Age Distribution Graph
plt.figure(figsize=(8,5))
sns.histplot(df["Age"], bins=20, kde=True)
plt.title("Age Distribution")
plt.show()
#Correaltion Heatmap 
plt.figure(figsize=(10,6))

sns.heatmap(
    df.corr(numeric_only=True),
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Matrix")
plt.show()

#Saving the cleaned titanic file 


df = pd.get_dummies(
    df,
    columns=["Sex", "Embarked"],
    drop_first=True
)

correlation = df.corr(numeric_only=True)

print(correlation["Survived"].sort_values(ascending=False))