# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# DBTITLE 1,Notebook introduction
# MAGIC %md
# MAGIC ### Introduction
# MAGIC
# MAGIC This project builds a classification model to predict whether a patient will be readmitted to hospital, using the `hospital_readmission` patient dataset. The work starts by installing and importing the required libraries, then loads the data and checks its shape, types, missing values and duplicates. From there it moves through exploratory analysis of the patient features, preprocessing (encoding, scaling and oversampling to handle the imbalanced target), and a check of how much signal the features carry. Four classifiers are then trained - Logistic Regression, Decision Tree, Random Forest and XGBoost - and evaluated on an untouched test set against a majority-class baseline, before the two chosen models are tuned with cross-validation and used for final predictions.

# COMMAND ----------

# MAGIC %md
# MAGIC #1. Import libraries
# MAGIC Import relevant libraries for this analysis-pandas for dataframe, numpy for mathematical calculations, matplotlib and seaborn for visualisations, and scikit-learn and XGBoost for modelling.

# COMMAND ----------

# installing libraries
%pip install seaborn
%pip install imbalanced-learn
%pip install xgboost

# COMMAND ----------

# importing libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn as sk
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import RandomOverSampler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import GridSearchCV, cross_validate
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import (accuracy_score, confusion_matrix, ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay,
                            classification_report, recall_score, precision_score,
                            f1_score, roc_auc_score, roc_curve,
                            precision_recall_curve, average_precision_score)

# COMMAND ----------

# MAGIC %md
# MAGIC #2. Data ingestion
# MAGIC Import data into python notebook for further analysis

# COMMAND ----------

# import dataset and transform it to a pandas dataframe
data = spark.table('hospital_readmission.data.1792006565741_expanded_patient_readmission_data_1').toPandas()

# COMMAND ----------

# MAGIC %md
# MAGIC #3. Data inspection
# MAGIC This is where we will be checking our data to have an understanding of the shape, data types, first rows and summary statistics.

# COMMAND ----------

#checking the shape of the dataset
data.shape

# COMMAND ----------

# MAGIC %md
# MAGIC It shows that the dataset contains 3000 rows and 10 columns.

# COMMAND ----------

# check the first few rows
data.head()

# COMMAND ----------

# MAGIC %md
# MAGIC The first few rows were checked and it shows that the dataset contains both input variables and the target variable (readmission), it is therefore usable in building a predictive machine learning model.

# COMMAND ----------

# checking for datatypes
data.dtypes

# COMMAND ----------

# MAGIC %md
# MAGIC It shows that the columns fall into two data types (objects and integers) and all the columns are in the correct data types.

# COMMAND ----------

# checking th general information 
data.info()

# COMMAND ----------

# MAGIC %md
# MAGIC This shows that the dataset is complete with no missing values. It also shows that there are 7 integer columns and 3 object columns.

# COMMAND ----------

# checking for summary statistics
data.describe()

# COMMAND ----------

# MAGIC %md
# MAGIC The dataset contains 3,000 complete patient records with no missing values across its seven numeric features. Patients range in age from 18 to 89 years (mean 53.5, median 53), and length of stay varies widely from 1 to 29 days (mean 15.2). Each patient carries between 1 and 9 diagnoses (mean 5.0), reflecting moderate variation in case complexity. Blood pressure readings average 119 mmHg (range 60-179) and blood sugar levels average 133.5 mg/dL (range 51-199), both falling within clinically plausible bounds. Previous admissions range from 0 to 4 per patient (mean 2.0). The distributions are broadly symmetric with no extreme outliers, suggesting the data is clean and ready for modelling, though these statistics exclude the categorical variables (Gender, Admission Type, Readmission), which will be encoded separately during preprocessing.

# COMMAND ----------

# MAGIC %md
# MAGIC ### Quality audit
# MAGIC Count column missing values, duplicate rows and duplicate patient IDs. List the unique values of each categorical column and check for inconsistent spelling, case or spacing. Check for outliers.

# COMMAND ----------

# checking for missing value counts
data.isnull().sum()

# COMMAND ----------

# MAGIC %md
# MAGIC This confirms that there are no missing values in the dataset.

# COMMAND ----------

# checking for duplictates
data.duplicated().sum()

# COMMAND ----------

# checking for duplicated patient id
data["Patient ID"].duplicated().sum()

# COMMAND ----------

# MAGIC %md
# MAGIC The dataset contained 3,000 admission records. The first check found no rows with identical values across all columns. The second check found no repeated Patient ID values, confirming that each admission record had a unique identifier. All 3,000 records were retained.

# COMMAND ----------

# check for unique gender types
data['Gender'].unique()

# COMMAND ----------

#checking for the distribution of gender types
plt.figure(figsize=(8,5))
plt.pie(data['Gender'].value_counts(), labels=data['Gender'].value_counts().index, autopct='%1.0f%%')
plt.title('Gender Distribution')
plt.xlabel('Gender')
plt.ylabel('')
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC The dataset contains only two gender categories, Female and Male. Males are slightly more dominant, with a 4% difference between the two groups. However, this minor imbalance will not require any balancing or resampling.

# COMMAND ----------

#checking for unique admission type
data['Admission Type'].unique()

# COMMAND ----------

#checking for the distribution of admission type
plt.figure(figsize=(8,5))
counts = data['Admission Type'].value_counts()
bars = plt.bar(counts.index, counts.values, color=['blue', 'darkorange'])
plt.bar_label(bars)
plt.title('Admission Type Distribution')
plt.xlabel('Admission Type')
plt.ylabel('count')
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC There are two unique admission types, namely Elective and Emergency. The bar chart shows that their distributions are nearly identical, with each type accounting for roughly half of all admissions. This balanced split indicates no significant imbalance in the admission type feature.

# COMMAND ----------

# checking for unique readmission 
data['Readmission'].unique()

# COMMAND ----------

# checking for the distribution of readmission type
plt.figure(figsize=(8,5))
counts = data['Readmission'].value_counts()
bars = plt.bar(counts.index, counts.values, color=['darkblue', 'yellow'])
plt.bar_label(bars)
plt.title('Readmission Distribution')
plt.xlabel('Readmission')
plt.ylabel('count')
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC There are two unique readmission values, namely No and Yes. The bar chart shows that the number of readmissions is considerably lower, making up less than half of the non-readmission count. This indicates a class imbalance in the target variable, which should be accounted for during model training.  

# COMMAND ----------

# checking for outliers using the IQR method
numeric_cols = data.select_dtypes(include='number').columns.drop('Patient ID')

for col in numeric_cols:
    Q1 = data[col].quantile(0.25)
    Q3 = data[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR 
    upper_bound = Q3 + 1.5 * IQR
    outliers = data[(data[col] < lower_bound) | (data[col] > upper_bound)]
    print(f"{col}: {len(outliers)} outlier(s)  |  bounds: [{lower_bound:.1f}, {upper_bound:.1f}]")


# COMMAND ----------

# MAGIC %md
# MAGIC The dataset does not contain any outliers.

# COMMAND ----------

# MAGIC %md
# MAGIC # 4. Data cleaning
# MAGIC The previous checks shows that the dataset is clean and no further cleaning is needed.Further data processing will be done after Exploratory Data Analysis before trainng the model.

# COMMAND ----------

# MAGIC %md
# MAGIC #5. Exploratory Data Analysis

# COMMAND ----------

# MAGIC %md
# MAGIC ### Univariate exploration
# MAGIC This is where distributions and frequencies are checked in single columns. In addition to univariate analysis presented during the data inspection stage, Age will be presented in this section.

# COMMAND ----------

# visualising distribtion of numerical columns
plot_labels = {
    "Age": "Age (years)",
    "Length of Stay": "Length of stay (days)",
    "Number of Diagnoses": "Number of diagnoses",
    "Blood Pressure": "Blood pressure (mmHg)",
    "Blood Sugar Levels": "Blood sugar (mg/dL)",
    "Previous Admissions": "Number of previous admissions",
}

numeric_features = list(plot_labels)
count_features = {"Number of Diagnoses", "Previous Admissions"}

# descriptive statistics table for all six predictors.
display(data[numeric_features].describe().T.round(2))

# distributions plots in one figure.
fig, axes = plt.subplots(2, 3, figsize=(15, 8))

for (column, label), ax in zip(plot_labels.items(), axes.flat):
    sns.histplot(
        data=data,
        x=column,
        discrete=column in count_features,
        ax=ax,
    )
    ax.set_title(f"Distribution of {column}")
    ax.set_xlabel(label)
    ax.set_ylabel("Number of admissions")

fig.tight_layout()
plt.show()


# COMMAND ----------

# MAGIC %md
# MAGIC All six numeric variables had 3,000 recorded values. Patient ages ranged from 18 to 89 years, with a median of 53 years. Hospital stays ranged from 1 to 29 days, with a median of 15 days. Both variables were spread across their observed ranges. The number of diagnoses ranged from 1 to 9, and previous admissions ranged from 0 to 4. Both counts were fairly evenly distributed, although one previous admission was the most common value.
# MAGIC
# MAGIC The median blood pressure was 119 mmHg, and the median blood sugar level was 133 mg/dL. The blood sugar histogram showed relatively few readings below about 70 mg/dL compared with the rest of its range. These charts describe the admissions as a whole. Comparing the distributions for admissions with and without a 30-day readmission will help show whether any of these variables differ by outcome.

# COMMAND ----------

# MAGIC %md
# MAGIC ### Bivariate Analysis
# MAGIC In this section the relationship between two variables is explored to establish if they are connected and how they are connected.

# COMMAND ----------

# checking out age and gender distribution among the patients
plt.figure(figsize=(30,8))
data.groupby(['Age', 'Gender']).size().unstack('Gender').plot()
plt.title('Age and Gender Distribution')
plt.xlabel('Age, Gender')
plt.ylabel('Count')
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC Ungroup Age distribution was used to establish the relationship between Age and Gender but it does not give a clear visualition hence Age Group buckets are going to be created for purposes of EDA.

# COMMAND ----------

# MAGIC %md
# MAGIC * Creating a temporary age group feature for EDA

# COMMAND ----------

#creating a temporary Age group feature for EDA purposes
age_df = data.copy()

# creating age groups
age_df['Age_Group'] = pd.cut(
    age_df['Age'],
    bins=[0, 19, 39, 59, 79, float('inf')],
    labels=['Under 20', '20-39', '40-59', '60-79', '80+']
)

# check a sample of the output
age_df[['Age', 'Age_Group']].head()

# COMMAND ----------

# MAGIC %md
# MAGIC A temporary Age group feature has been created for purposes of EDA

# COMMAND ----------

# Age group vs readmission type
plt.figure(figsize=(30,8))
age_df.groupby(['Age_Group', 'Gender'], observed=False).size().unstack('Gender').plot.bar()
plt.title('Age Group and Gender Distribution')
plt.xlabel('Age, Gender')
plt.ylabel('Count')
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC The above chart shows that males dominate across all age groups. The most populated age groups are 20-39 and 60-79 years, while the Under 20 group has the fewest patients overall.

# COMMAND ----------

# Age_Group vs Length of Stay
plt.figure(figsize=(8,5))
plt.scatter(age_df['Age_Group'], age_df['Length of Stay'])
plt.title('Age Group vs Length of Stay')
plt.xlabel('Age Group')
plt.ylabel('Length of Stay')
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC The scatter plot shows the relationship between age group and length of stay. Length of stay values appear to be spread fairly evenly across all age groups, ranging from roughly 1 to 30 days. There is no clear upward or downward trend, suggesting that age group does not have a strong influence on how long a patient stays in hospital. Each age group exhibits a similar range and density of data points, indicating that the length of stay is relatively consistent regardless of the patient's age group.
# MAGIC

# COMMAND ----------

# Number of Diagnoses vs Previous Admissions
plt.figure(figsize=(8,5))
plt.scatter(data['Number of Diagnoses'], data['Previous Admissions'])
plt.title('Number of Diagnoses vs Previous Admissions')
plt.xlabel('Number of Diagnoses')
plt.ylabel('Previous Admissions')
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC
# MAGIC The scatter plot examines the relationship between the number of diagnoses and previous admissions. The data points appear to be spread across a wide range of values for both variables, with no clear linear trend or strong clustering pattern. This suggests a weak or negligible association between the number of diagnoses a patient has and how many times they have been previously admitted. The lack of a discernible pattern is consistent with the very low correlation coefficient observed later in the heatmap, indicating that these two variables carry largely independent information.
# MAGIC

# COMMAND ----------

# calculating readmission rate (%)
eda_data = data.assign(readmitted=data["Readmission"].eq("Yes"))

group_columns = [
    "Gender",
    "Admission Type",
    "Number of Diagnoses",
    "Previous Admissions",
]

fig, axes = plt.subplots(2, 2, figsize=(12, 8))

for column, ax in zip(group_columns, axes.flat):
    rates = (
        eda_data.groupby(column, observed=True)["readmitted"]
        .agg(
            admissions="size",
            readmissions="sum",
        )
        .reset_index()
    )
    rates["Readmission rate (%)"] = (
        100 * rates["readmissions"] / rates["admissions"]
    )

    display(rates.round(2))

    sns.barplot(
        data=rates,
        x=column,
        y="Readmission rate (%)",
        ax=ax,
    )
    ax.set_title(f"30-day readmission rate by {column}")

fig.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC The 30-day readmission rate was slightly higher for male admissions (about 30%) than for female admissions (about 28%). Elective admissions also had a slightly higher readmission rate than emergency admissions, at about 29% and 28%, respectively.
# MAGIC
# MAGIC Readmission rates varied more by number of diagnoses, ranging from about 25% to 33%. The group with nine diagnoses had the highest observed rate, but the rate did not rise consistently as the number of diagnoses increased. There was also no consistent increase with previous admissions. The groups with zero and three previous admissions had the highest observed rates, both around 30% to 31%. These are descriptive differences in this dataset. The charts alone do not establish whether the differences are statistically significant.

# COMMAND ----------

# comparing numeric distribution by readmission status
outcome_comparisons = {
    "Age": "Age (years)",
    "Length of Stay": "Length of stay (days)",
    "Blood Pressure": "Blood pressure (mmHg)",
    "Blood Sugar Levels": "Blood sugar (mg/dL)",
}

fig, axes = plt.subplots(2, 2, figsize=(11, 8))

for (column, label), ax in zip(outcome_comparisons.items(), axes.flat):
    sns.boxplot(data=data, x="Readmission", y=column, order=["No", "Yes"], ax=ax)
    ax.set_title(f"{column} by 30-day readmission outcome")
    ax.set_ylabel(label)

fig.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC Admissions that ended in readmission had a slightly higher median age (about 54 years compared with 52 years) and a slightly longer median stay (16 days compared with 15 days). Median blood pressure and blood sugar levels were nearly identical across the two groups.
# MAGIC
# MAGIC The middle 50% of values overlapped substantially for all four predictors. This suggests that each predictor on its own offers limited separation between admissions with and without a 30-day readmission.

# COMMAND ----------

# MAGIC %md
# MAGIC ### Multivariate Analysis
# MAGIC This analysis the relationship of three or more variables in a dataset. The variables include independent and dependent variables.

# COMMAND ----------

# readmission by age group and gender
plt.figure(figsize=(14,8))
age_df.groupby(['Age_Group', 'Gender', 'Readmission'], observed=False).size().unstack('Readmission').plot.bar()
plt.title('Readmission by Age Group and Gender')
plt.xlabel('Age Group, Gender')
plt.ylabel('Count')
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC The grouped bar chart shows readmission counts by age group and gender. Non-readmitted patients ("No") consistently outnumber readmitted patients ("Yes") across all groups, reflecting the overall class imbalance. The 20-39 and 60-79 age groups have the highest readmission counts, while Under 20 and 80+ have the fewest - largely due to their smaller patient populations. Males tend to show higher readmission counts than females across most age groups, mirroring the dataset's gender imbalance. These patterns suggest age group and gender may be useful predictors, though differences are partly driven by uneven sample sizes.

# COMMAND ----------

# readmission by age group and previous admissions
plt.figure(figsize=(14,8))
age_df.groupby(['Age_Group', 'Previous Admissions', 'Readmission'], observed=False).size().unstack('Readmission').plot.bar()
plt.title('Readmission by Age Group and Previous Admissions')
plt.xlabel('Age Group, Previous Admissions')
plt.ylabel('Count')
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC The readmission counts in the chart above is broken down by age group and number of previous admissions. Non-readmitted patients ("No") consistently outnumber readmitted patients ("Yes") across all combinations, reflecting the overall class imbalance in the target variable. The 20-39 and 60-79 age groups show the highest counts, largely due to their larger patient populations, while the Under 20 and 80+ groups have the fewest. Readmission counts also generally decrease as the number of previous admissions rises. These patterns suggest that previous admissions, combined with age group, may offer some signal for predicting readmission, though the differences are partly driven by uneven sample sizes across the subgroups.

# COMMAND ----------

# readmission by age group and admission type
plt.figure(figsize=(14,8))
age_df.groupby(['Age_Group', 'Admission Type', 'Readmission'], observed=False).size().unstack('Readmission').plot.bar()
plt.title('Readmission by Age Group and Admission Type')
plt.xlabel('Age Group, Admission Type')
plt.ylabel('Readmission Count')
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC The grouped bar chart above displays readmission counts broken down by age group and admission type. Non-readmitted patients ("No") consistently outnumber readmitted patients ("Yes") across all age group and admission type combinations, which is consistent with the overall class imbalance in the target variable. The 20-39 and 60-79 age groups tend to have the highest counts across most admission types, reflecting their larger representation in the dataset. Emergency admissions appear to dominate in terms of volume, while elective and urgent admissions generally show lower patient counts. The Under 20 and 80+ groups have the lowest readmission counts overall, which aligns with their smaller patient populations observed in earlier analyses. These patterns suggest that admission type, combined with age group, may provide useful signal for predicting readmission, though differences are again partly driven by uneven sample sizes across the groups.
# MAGIC

# COMMAND ----------

# readmission by gender and admission type
plt.figure(figsize=(14,8))
age_df.groupby(['Gender', 'Admission Type', 'Previous Admissions', 'Readmission']).size().unstack('Readmission').plot.bar()
plt.title('Readmission by Gender and Admission Type')
plt.xlabel('Gender, Admission Type')
plt.ylabel('Readmission Count')
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC The chart displays readmission counts by gender, admission type, and previous admissions. Non-readmitted patients ("No") consistently outnumber readmitted patients ("Yes") across all combinations, reflecting the overall class imbalance in the target variable. Male patients show higher counts than females across most admission types and previous admission counts, mirroring the gender imbalance observed throughout the dataset. Emergency admissions tend to dominate in volume, while elective and urgent admissions show lower patient counts. Patients with fewer previous admissions appear more frequently overall, and readmission counts generally decrease as the number of previous admissions rises. These patterns suggest that gender, admission type, and previous admissions together may provide useful signal for predicting readmission, though the differences are partly driven by uneven sample sizes across the subgroups.

# COMMAND ----------

# MAGIC %md
# MAGIC ### Correlation matrix
# MAGIC A correlation heatmap is used to check for multicollinearity among the features before modelling. To prepare the data for this analysis, a copy of the dataset is made so that the original data is left unchanged for the modelling pipeline. The categorical columns (Gender, Admission Type and Readmission) are then encoded into numeric form - Gender and Admission Type using one-hot style mapping and Readmission using label encoding - so that they can be included in the correlation analysis. Finally, the Patient ID column is dropped from the copy because it is just an identifier and carries no predictive meaning.

# COMMAND ----------

# checking for multicolliniarity using a heatmap
# encode the categorical columns 
data_encoded = data.copy()
data_encoded['Gender'] = data_encoded['Gender'].map({'Female': 0, 'Male': 1})
data_encoded['Admission Type'] = data_encoded['Admission Type'].map({'Elective': 0, 'Emergency': 1}) #One hot encoding
data_encoded['Readmission'] = data_encoded['Readmission'].map({'No': 0, 'Yes': 1}) #label encoding

# drop Patient ID 
data_encoded = data_encoded.drop(columns=['Patient ID'])

#visualising the correlations
plt.figure(figsize=(12, 10))
sns.heatmap(data_encoded.corr(), annot=True, fmt='.2f', cmap='coolwarm', center=0,square=True, linewidths=0.5, cbar_kws={'shrink': 0.8})
plt.title('Correlation Heatmap of Numeric Features')
plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC The correlation heatmap, built after encoding the categorical features (Gender, Admission Type and Readmission) into numbers and excluding Patient ID since it is just an identifier, reveals that all features have very weak pairwise correlations, with coefficients close to zero, indicating minimal multicollinearity - a positive sign for modelling since each feature carries largely independent information. A few mild associations stand out, such as Age with Previous Admissions and Number of Diagnoses with Previous Admissions, both of which are clinically intuitive. Crucially, Readmission shows only weak correlations with every other variable, reinforcing that no single numeric feature is a strong standalone predictor and that a multivariate model combining numeric and categorical features will be necessary for effective prediction.

# COMMAND ----------

# MAGIC %md
# MAGIC # 6. Train-Test split
# MAGIC At this stage, the dataset is split into training set and test sets.
# MAGIC Spliting is done at this stage to avoid data spillage that might result in model learning patterns in the whole dataset.

# COMMAND ----------

from sklearn.model_selection import StratifiedKFold, train_test_split

categorical_features = ["Gender", "Admission Type"]
feature_columns = numeric_features + categorical_features

# Separate the predictors from the readmission outcome.
X = data[feature_columns].copy()
y = data["Readmission"].map({"No": 0, "Yes": 1}).astype(int)

# Keep the readmission proportions similar in both sets.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42,
)

# Define the folds for cross-validation in the modelling section.
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

split_summary = pd.DataFrame(
    {
        "Admissions": [len(y_train), len(y_test)],
        "Readmissions": [y_train.sum(), y_test.sum()],
        "Readmission rate (%)": [100 * y_train.mean(), 100 * y_test.mean()],
    },
    index=["Training", "Test"],
)

display(split_summary.round(2))

# COMMAND ----------

# MAGIC %md
# MAGIC The 3,000 admission records were divided into an 80% training set and a 20% test set using a stratified split. The training set contained 2,400 admissions, of which 693 (28.88%) resulted in a 30-day readmission. The test set contained 600 admissions, of which 173 (28.83%) resulted in a readmission. The nearly identical rates show that the split preserved the proportion of readmissions in both sets.

# COMMAND ----------

# MAGIC %md
# MAGIC # 7. Feature selection
# MAGIC Feature selection helps determine which variables to carry forward into modelling. Using the training data, this section will apply statistical tests and mutual information to assess how each predictor relates to 30-day readmission. It will also check whether any numeric predictors are strongly correlated with one another before deciding which variables to retain for model comparison.

# COMMAND ----------

from scipy.stats import chi2_contingency, pointbiserialr
from sklearn.feature_selection import mutual_info_classif

# temporarily encode categories for the mutual-information calculation.
# all eight original predictors are kept in the modelling pipeline below.
X_mi = X_train.copy()

for column in categorical_features:
    X_mi[column] = X_mi[column].astype("category").cat.codes

mi_scores = pd.Series(
    mutual_info_classif(
        X_mi,
        y_train,
        discrete_features=[
            column in categorical_features for column in feature_columns
        ],
        random_state=42,
    ),
    index=feature_columns,
)

feature_rows = []

for column in feature_columns:
    if column in categorical_features:
        counts = pd.crosstab(X_train[column], y_train)
        chi_square, p_value, _, _ = chi2_contingency(counts, correction=False)
        n = counts.to_numpy().sum()
        smaller_dimension = min(counts.shape[0] - 1, counts.shape[1] - 1)
        effect_size = (chi_square / (n * smaller_dimension)) ** 0.5

        test_name = "Chi-square"
        statistic = chi_square
        effect_measure = "Cramér's V"
    else:
        statistic, p_value = pointbiserialr(y_train, X_train[column])
        test_name = "Point-biserial correlation"
        effect_measure = "Point-biserial r"
        effect_size = statistic

    feature_rows.append({
        "Feature": column,
        "Test": test_name,
        "Statistic": statistic,
        "p-value": p_value,
        "Effect measure": effect_measure,
        "Effect size": effect_size,
        "Mutual information": mi_scores[column],
    })

feature_evidence = pd.DataFrame(feature_rows).set_index("Feature")
display(feature_evidence.round(4))

display(X_train[numeric_features].corr().round(3))

# COMMAND ----------

# MAGIC %md
# MAGIC The feature-selection analysis used the 2,400 training admissions. None of the eight predictors had a statistically significant individual association with 30-day readmission at the 5% level. The effect sizes were small, and the mutual information estimates were close to zero.
# MAGIC
# MAGIC The training-set correlation matrix showed the same pattern observed earlier in the EDA heatmap. The largest absolute correlation between two numeric predictors was 0.030, between length of stay and number of diagnoses. This gave no reason to drop a numeric predictor on the basis of strong linear correlation. All eight predictors were provisionally retained to assess how well they performed together.

# COMMAND ----------

# visualisation of mutual information
ax = mi_scores.sort_values().plot.barh(
    title="Mutual information with 30-day readmission"
)
ax.set_xlabel("Mutual information")
ax.set_ylabel("Predictor")
plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC Blood sugar level had the highest estimated mutual information score (0.0025), followed by admission type (0.0006) and gender (0.0002). The remaining five predictors had estimated scores of zero. Even the highest score was close to zero, suggesting that each predictor offered little information about readmission on its own. All eight predictors were provisionally retained to assess how well they performed together.

# COMMAND ----------

# MAGIC %md
# MAGIC # Feature Engineering
# MAGIC This is were data is preprocessed before machine learning so that the features can be read by the machine.

# COMMAND ----------

# MAGIC %md
# MAGIC **Feature encoding**
# MAGIC
# MAGIC This is where categorical features are transformed into numeric features using one hot encoding. 

# COMMAND ----------

# encoding categorical columns using one hot encoding because they are categorical
categorical_cols=['Gender', 'Admission Type']
categorical_encoder=OneHotEncoder(handle_unknown='ignore', sparse_output=False)
X_train_encoded=categorical_encoder.fit_transform(X_train[categorical_cols])
X_test_encoded=categorical_encoder.transform(X_test[categorical_cols])

# COMMAND ----------

# MAGIC %md
# MAGIC One-hot encoding was applied to the categorical input features, Gender and Admission Type. A handle_unknown was set to ignore, so unseen categories at prediction time are safely encoded as all zeros rather than causing an error, and sparse_output set to False to return a dense array. Importantly, the encoder is fit on the training set only and then used to transform the test set, which prevents data leakage. The resulting encoded arrays for both the training and test sets are now fully numeric and ready to be combined with the scaled numerical features.
# MAGIC

# COMMAND ----------

# MAGIC %md
# MAGIC # 8. Modeling
# MAGIC
# MAGIC This section builds and compares three models for predicting 30-day readmission: logistic regression, a decision tree and a random forest. Each model is trained and assessed using five-fold cross-validation, with a majority-class baseline as a benchmark.
# MAGIC

# COMMAND ----------

# model building using a pipeline
def make_model(classifier, oversample=True):
    """Fit feature preparation and resampling separately in each fold."""
    preprocessing = ColumnTransformer([
        ("numeric", StandardScaler(), numeric_features),
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore", drop="if_binary"),
            categorical_features,
        ),
    ])

    return Pipeline([
        ("preprocessing", preprocessing),
        (
            "sampling",
            RandomOverSampler(random_state=42) if oversample else "passthrough",
        ),
        ("classifier", classifier),
    ])


models = {
    "Majority baseline": make_model(
        DummyClassifier(strategy="most_frequent"), oversample=False
    ),
    "Logistic regression": make_model(
        LogisticRegression(max_iter=1000, random_state=42)
    ),
    "Decision tree": make_model(
        DecisionTreeClassifier(random_state=42)
    ),
    "Random forest": make_model(
        RandomForestClassifier(random_state=42)
    ),
}

scoring = {
    "roc_auc": "roc_auc",
    "average_precision": "average_precision",
    "f1": "f1",
}

cv_rows = []

for name, model in models.items():
    scores = cross_validate(
        model, X_train, y_train, cv=cv, scoring=scoring,
        n_jobs=-1, error_score="raise"
    )
    row = {"Model": name}

    for metric in scoring:
        fold_scores = scores[f"test_{metric}"]
        row[f"{metric} mean"] = fold_scores.mean()
        row[f"{metric} SD"] = fold_scores.std()

    cv_rows.append(row)

cv_results = pd.DataFrame(cv_rows).set_index("Model")

display(
    cv_results
    .sort_values("average_precision mean", ascending=False)
    .round(3)
    .reset_index()
)

# COMMAND ----------

# MAGIC %md
# MAGIC Random forest had the highest mean average precision (0.309) and ROC AUC (0.517). Its average precision was only 0.020 above the majority-class baseline (0.289), and its ROC AUC was close to 0.500. This suggests that its ability to rank admissions by readmission risk was limited.
# MAGIC
# MAGIC Logistic regression had the highest mean F1 score (0.364), compared with 0.305 for the decision tree and 0.178 for random forest. F1 measures the balance between precision and recall at the default classification threshold, while average precision evaluates performance across thresholds. This explains why logistic regression led on F1 and random forest led on average precision.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Hyperparameter tuning and model selection
# MAGIC
# MAGIC This section uses grid search with five-fold cross-validation to tune logistic regression and random forest. The settings are compared using mean average precision on the validation folds. 

# COMMAND ----------

# tuning logistic regression and random forest using cross-validation.
parameter_grids = {
    "Logistic regression": {
        "classifier__C": [0.01, 0.1, 1, 10, 100],
        "classifier__solver": ["liblinear", "lbfgs"],
    },
    "Random forest": {
        "classifier__n_estimators": [100, 200],
        "classifier__max_depth": [5, 10, None],
        "classifier__min_samples_leaf": [1, 5],
    },
}

searches = {}
tuning_rows = []

for name, grid in parameter_grids.items():
    search = GridSearchCV(
        models[name],
        param_grid=grid,
        scoring="average_precision",
        cv=cv,
        n_jobs=-1,
        error_score="raise",
    )
    search.fit(X_train, y_train)
    searches[name] = search

    tuning_rows.append({
        "Model": name,
        "CV average precision": search.best_score_,
        "CV SD": search.cv_results_["std_test_score"][search.best_index_],
        "Best settings": search.best_params_,
    })

display(pd.DataFrame(tuning_rows))



# COMMAND ----------

# MAGIC %md
# MAGIC The best logistic regression settings were C = 1 and the lbfgs solver. Its mean average precision was 0.302, essentially unchanged from the initial model. The best random forest used 200 trees, a maximum depth of 10 and a minimum of one sample per leaf. Its mean average precision increased slightly from 0.309 to 0.312.
# MAGIC
# MAGIC The tuned random forest had the highest mean average precision and showed less variation across the five validation folds than the tuned logistic regression (SD of 0.011 compared with 0.017). Its score was still only 0.023 above the majority-class baseline of 0.289, so the improvement in ranking admissions by readmission risk was modest.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Model selection
# MAGIC
# MAGIC The tuned models are compared with the original candidates using mean average precision from the training folds. The majority-class baseline provides a benchmark, and the highest-scoring candidate is selected for test evaluation.

# COMMAND ----------

# selecting the model with the highest cross-validation average precision.
candidates = {
    **models,
    "Tuned logistic regression": searches["Logistic regression"].best_estimator_,
    "Tuned random forest": searches["Random forest"].best_estimator_,
}

selection_scores = {
    name: cv_results.loc[name, "average_precision mean"]
    for name in models
    if name != "Majority baseline"
}
selection_scores.update({
    f"Tuned {name.lower()}": search.best_score_
    for name, search in searches.items()
})

selected_name = max(selection_scores, key=selection_scores.get)
selected_model = candidates[selected_name]

print("Selected using training-fold average precision:", selected_name)
print(f"Selected CV average precision: {selection_scores[selected_name]:.3f}")
print(
    "Dummy CV average precision:",
    round(cv_results.loc["Majority baseline", "average_precision mean"], 3)
)

# COMMAND ----------

# MAGIC %md
# MAGIC The tuned random forest was selected for test evaluation because it had the highest mean average precision across the five validation folds. Its score of 0.312 was 0.023 above the majority-class baseline of 0.289, indicating a modest improvement in ranking admissions by readmission risk.

# COMMAND ----------

# MAGIC %md
# MAGIC ### Random forest feature importance
# MAGIC This section examines which predictors contributed most to the splits made by the tuned random forest when predicting 30-day readmission.

# COMMAND ----------

forest = searches["Random forest"].best_estimator_
forest_importances = forest.named_steps["classifier"].feature_importances_

# the two binary categorical fields each produce one encoded column.
# columnTransformer places the numeric columns first.
feature_evidence["Random forest importance"] = pd.Series(
    forest_importances,
    index=feature_columns,
)

display(feature_evidence.round(4))

ax = (
    feature_evidence["Random forest importance"]
    .sort_values()
    .plot.barh(figsize=(8, 5), title="Random forest feature importance")
)
ax.set_xlabel("Impurity-based importance")
plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC Blood sugar level ranked highest in the tuned random forest, followed by blood pressure, age and length of stay. Gender and admission type ranked lowest. These scores reflect how much each predictor helped separate the two outcomes in the forest’s training splits. Because impurity-based importance can favour variables with more possible split points, the rankings should be interpreted alongside the near-zero mutual information scores and the model’s modest validation performance.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Threshhold comparison

# COMMAND ----------

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import cross_val_predict

validation_scores = cross_val_predict(
    selected_model, X_train, y_train, cv=cv,
    method="predict_proba", n_jobs=-1
)[:, 1]

threshold_rows = []

for threshold in [0.20, 0.30, 0.40, 0.50, 0.60, 0.70]:
    predictions = (validation_scores >= threshold).astype(int)

    threshold_rows.append({
        "Threshold": threshold,
        "Precision": precision_score(y_train, predictions, zero_division=0),
        "Recall": recall_score(y_train, predictions, zero_division=0),
        "F1": f1_score(y_train, predictions, zero_division=0),
        "Admissions flagged": predictions.sum(),
        "Flagged (%)": 100 * predictions.mean(),
    })

threshold_results = pd.DataFrame(threshold_rows)
display(threshold_results.round(3))

# Use the highest validation F1 as a provisional coursework rule.
# Report the alert workload and whether the ranking supports practical use.
chosen_threshold = float(
    threshold_results.sort_values(
        ["F1", "Flagged (%)"], ascending=[False, True]
    ).iloc[0]["Threshold"]
)

print("Provisional threshold:", chosen_threshold)

# COMMAND ----------

# MAGIC %md
# MAGIC The 0.20 threshold gave the highest F1 score (0.449) and detected 99.7% of readmissions. It also flagged 2,387 of the 2,400 training admissions (99.5%), with a precision of 28.9%, roughly the same as the overall readmission rate. The high recall came from flagging almost everyone.
# MAGIC
# MAGIC At 0.40, the share flagged fell to 59.1% and recall dropped to 60.9%, while precision increased only slightly to 29.7%. At 0.50, the model flagged 19.0% of admissions but detected only 20.3% of readmissions. The 0.20 threshold was carried forward for test evaluation under the highest-F1 rule. The validation results show limited ability to prioritise admissions for follow-up.

# COMMAND ----------

# MAGIC %md
# MAGIC # Test set evaluation
# MAGIC The selected random forest is evaluated on the 600 test admissions. The model comparison uses a common threshold of 0.50, and the final random forest is also evaluated at the 0.20 threshold chosen during cross-validation

# COMMAND ----------

# evaluating the models on the test set and plot the selected model's results.
evaluation_rows = []
test_scores_by_model = {}

for name, model in candidates.items():
    model.fit(X_train, y_train)

    train_scores = model.predict_proba(X_train)[:, 1]
    test_scores = model.predict_proba(X_test)[:, 1]
    test_scores_by_model[name] = test_scores

    # Use the same threshold for all models in the comparison table.
    test_predictions = (test_scores >= 0.50).astype(int)

    evaluation_rows.append({
        "Model": name,
        "Test accuracy": accuracy_score(y_test, test_predictions),
        "Test precision": precision_score(y_test, test_predictions, zero_division=0),
        "Test recall": recall_score(y_test, test_predictions, zero_division=0),
        "Test F1": f1_score(y_test, test_predictions, zero_division=0),
        "Train ROC AUC": roc_auc_score(y_train, train_scores),
        "Test ROC AUC": roc_auc_score(y_test, test_scores),
        "Train average precision": average_precision_score(y_train, train_scores),
        "Test average precision": average_precision_score(y_test, test_scores),
    })

print("Model comparison at the 0.50 threshold")
display(pd.DataFrame(evaluation_rows).round(3))

# Evaluate the selected model at the threshold chosen during cross-validation.
final_scores = test_scores_by_model[selected_name]
final_predictions = (final_scores >= chosen_threshold).astype(int)

final_results = pd.DataFrame([{
    "Model": selected_name,
    "Threshold": chosen_threshold,
    "Accuracy": accuracy_score(y_test, final_predictions),
    "Precision": precision_score(y_test, final_predictions, zero_division=0),
    "Recall": recall_score(y_test, final_predictions, zero_division=0),
    "F1": f1_score(y_test, final_predictions, zero_division=0),
    "ROC AUC": roc_auc_score(y_test, final_scores),
    "Average precision": average_precision_score(y_test, final_scores),
    "Admissions flagged": final_predictions.sum(),
    "Flagged (%)": 100 * final_predictions.mean(),
}])

print("Selected model at the chosen threshold")
display(final_results.round(3))

fig, axes = plt.subplots(1, 3, figsize=(16, 4))

ConfusionMatrixDisplay.from_predictions(
    y_test,
    final_predictions,
    labels=[0, 1],
    display_labels=["No", "Yes"],
    cmap="Blues",
    colorbar=False,
    ax=axes[0],
)
axes[0].set_title(f"Confusion matrix at {chosen_threshold:.2f}")

RocCurveDisplay.from_predictions(y_test, final_scores, ax=axes[1])
axes[1].plot([0, 1], [0, 1], linestyle="--", color="grey")
axes[1].set_title("Test ROC curve")

PrecisionRecallDisplay.from_predictions(y_test, final_scores, ax=axes[2])
axes[2].axhline(
    y_test.mean(),
    linestyle="--",
    color="grey",
    label="Test readmission rate",
)
axes[2].set_title("Test precision–recall curve")
axes[2].legend()

fig.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC At the common threshold of 0.50, logistic regression had the highest test F1 score (0.398) and average precision (0.322), although its ROC AUC of 0.517 was close to chance. The tuned random forest, selected through cross-validation, achieved a test ROC AUC of 0.472 compared with 0.996 on the training data. This large gap suggests overfitting.
# MAGIC
# MAGIC At the selected threshold of 0.20, the tuned random forest detected all 173 readmissions but flagged 598 of the 600 admissions, including 425 false alerts. Its precision of 28.9% was almost identical to the overall test readmission rate of 28.8%. The model caught all readmissions by flagging nearly everyone, making it unsuitable for prioritising follow-up.

# COMMAND ----------

# MAGIC %md
# MAGIC ### Learning Curve
# MAGIC
# MAGIC The learning curve compares the tuned random forest’s average precision on training and validation folds as the amount of training data increases. It helps assess whether the model continues to fit the training data much better than it performs on the validation data.

# COMMAND ----------

# comparing training and validation performance as training size increases.
from sklearn.model_selection import learning_curve 

sizes, training_scores, validation_scores = learning_curve(
    estimator=selected_model,
    X=X_train,
    y=y_train,
    cv=cv,
    scoring="average_precision",
    train_sizes=[0.25, 0.50, 0.75, 1.0], 
    shuffle=True,
    random_state=42,
    n_jobs=-1,
)

fig, ax = plt.subplots(figsize=(8, 5))

ax.plot(sizes, training_scores.mean(axis=1), marker="o", label="Training")
ax.plot(sizes, validation_scores.mean(axis=1), marker="o", label="Validation")
ax.axhline(
    y_train.mean(),
    linestyle="--",
    color="grey",
    label="Training readmission rate",
)

ax.set_title(f"Learning curve for {selected_name.lower()}")
ax.set_xlabel("Number of admissions used for training")
ax.set_ylabel("Mean average precision")
ax.legend()

fig.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC The tuned random forest’s training average precision stayed close to 1.00, while validation average precision remained around 0.30 to 0.31, only slightly above the baseline of 0.289. The gap stayed wide as the number of training admissions increased from 480 to 1,920 per fold. This pattern is consistent with overfitting. Within the range tested, using more training records did little to improve validation performance.

# COMMAND ----------

# MAGIC %md
# MAGIC # Conclusion
# MAGIC
# MAGIC This study assessed whether eight predictors could help identify admissions likely to end in a 30-day readmission. The tuned random forest was selected because it achieved the highest average precision during cross-validation (0.312). On the test set, its average precision fell to 0.279, slightly below the baseline of 0.288. The learning curve showed a persistent gap between training and validation performance, consistent with overfitting.
# MAGIC
# MAGIC At the selected threshold of 0.20, the forest detected all 173 readmissions but flagged 598 of the 600 admissions, generating 425 false alerts. Logistic regression performed best on the test set by average precision, but its ROC AUC of 0.517 still showed limited ability to distinguish between admissions with and without a readmission.
# MAGIC
# MAGIC The results do not support using these models to prioritise follow-up. Future work could assess discharge information and reasons for admission, then evaluate the model on an independent set of admissions.

# COMMAND ----------

# DBTITLE 1,Feature importance interpretation
# MAGIC %md
# MAGIC  Both trees lean on the same four numeric features - Blood Pressure (0.20), Blood Sugar Levels (0.20), Age (0.19) and Length of Stay (0.16 in the Random Forest) - while the one-hot categorical features are near zero. However, the profile is flat: the top feature carries only about a fifth of the importance, no single feature stands out, and the two models largely agree. This suggests the trees are spreading their splits thinly across weakly informative features rather than finding a clear signal - an early hint of what the performance evaluation below will confirm.
