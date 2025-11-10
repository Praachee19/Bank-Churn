import joblib
import pandas as pd
import numpy as np
import plotly
import plotly.express as px
import plotly.figure_factory as ff
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.preprocessing import  PolynomialFeatures, KBinsDiscretizer, FunctionTransformer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, MaxAbsScaler
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, LabelBinarizer, OrdinalEncoder
#Moudles related to feature selection
from sklearn.feature_selection import RFE, RFECV, SelectKBest,f_classif
from sklearn.linear_model import LogisticRegression, LinearRegression, ElasticNet, Lasso, Ridge
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import BaggingClassifier, BaggingRegressor,RandomForestClassifier,RandomForestRegressor
from sklearn.ensemble import GradientBoostingClassifier,GradientBoostingRegressor, AdaBoostClassifier, AdaBoostRegressor
from sklearn.naive_bayes import BernoulliNB, MultinomialNB, GaussianNB
from sklearn.svm import LinearSVC, LinearSVR, SVC, SVR
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score, precision_score, recall_score, f1_score,classification_report
data = pd.read_csv("bank_churners_clustered_original_data.csv")
data['Recency'] = 12 - data['Months_Inactive_12_mon'] # Calculate Recency as active months in the last year
frequency = data.groupby('CLIENTNUM')['Total_Trans_Ct'].sum().reset_index()
frequency.rename(columns={'Total_Trans_Ct': 'Frequency'}, inplace=True)
data = pd.merge(data, frequency, on='CLIENTNUM', how='left')
monetary = data.groupby('CLIENTNUM')['Total_Trans_Amt'].sum().reset_index()
monetary.rename(columns={'Total_Trans_Amt': 'Monetary'}, inplace=True)
data = pd.merge(data, monetary, on='CLIENTNUM', how='left')
print(data.head())
print(data[['Recency', 'Frequency', 'Monetary']].describe())
print(data['Recency'].value_counts())
print(data['Frequency'].value_counts())

data['R_quartile'] = pd.qcut(data['Recency'].rank(method='first'), 4, labels=False)
data['F_quartile'] = pd.qcut(data['Frequency'].rank(method='first'), 4, labels=False)
data['M_quartile'] = pd.qcut(data['Monetary'].rank(method='first'), 4, labels=False)
print(data.head())
data['RFM_Score'] = data['R_quartile'] + data['F_quartile'] + data['M_quartile']

data['Status'] = np.where(data['R_quartile'].isin([0, 1]), 'Active', 'Risky')



def assign_customer_value(score):
    if score <= 1:
        return 'Bronze'
    elif score <= 3:
        return 'Silver'
    elif score <= 5:
        return 'Gold'
    elif score <= 7:
        return 'Platinum'
    elif score <= 9:
        return 'Diamond'
    else:
        return 'VIP'

data['Customer_Value'] = data['RFM_Score'].apply(assign_customer_value)

print(data[['CLIENTNUM', 'R_quartile', 'F_quartile', 'M_quartile', 'RFM_Score', 'Status', 'Customer_Value']].head(50))
frequency = data.groupby('CLIENTNUM')['Total_Trans_Ct'].sum().reset_index()
frequency.rename(columns={'Total_Trans_Ct': 'Frequency'}, inplace=True)
data = pd.merge(data, frequency, on='CLIENTNUM', how='left')

monetary = data.groupby('CLIENTNUM')['Total_Trans_Amt'].sum().reset_index()
monetary.rename(columns={'Total_Trans_Amt': 'Monetary'}, inplace=True)
data = pd.merge(data, monetary, on='CLIENTNUM', how='left')
# 2. Frequency
if 'Frequency' not in data.columns:
    frequency = data.groupby('CLIENTNUM')['Total_Trans_Ct'].sum().reset_index()
    frequency.rename(columns={'Total_Trans_Ct': 'Frequency'}, inplace=True)
    data = pd.merge(data, frequency, on='CLIENTNUM', how='left')

# 3. Monetary
if 'Monetary' not in data.columns:
    monetary = data.groupby('CLIENTNUM')['Total_Trans_Amt'].sum().reset_index()
    monetary.rename(columns={'Total_Trans_Amt': 'Monetary'}, inplace=True)
    data = pd.merge(data, monetary, on='CLIENTNUM', how='left')# 2. Frequency
if 'Frequency' not in data.columns:
    frequency = data.groupby('CLIENTNUM')['Total_Trans_Ct'].sum().reset_index()
    frequency.rename(columns={'Total_Trans_Ct': 'Frequency'}, inplace=True)
    data = pd.merge(data, frequency, on='CLIENTNUM', how='left')

# 3. Monetary
if 'Monetary' not in data.columns:
    monetary = data.groupby('CLIENTNUM')['Total_Trans_Amt'].sum().reset_index()
    monetary.rename(columns={'Total_Trans_Amt': 'Monetary'}, inplace=True)
    data = pd.merge(data, monetary, on='CLIENTNUM', how='left')# 2. Frequency
if 'Frequency' not in data.columns:
    frequency = data.groupby('CLIENTNUM')['Total_Trans_Ct'].sum().reset_index()
    frequency.rename(columns={'Total_Trans_Ct': 'Frequency'}, inplace=True)
    data = pd.merge(data, frequency, on='CLIENTNUM', how='left')

# 3. Monetary
if 'Monetary' not in data.columns:
    monetary = data.groupby('CLIENTNUM')['Total_Trans_Amt'].sum().reset_index()
    monetary.rename(columns={'Total_Trans_Amt': 'Monetary'}, inplace=True)
    data = pd.merge(data, monetary, on='CLIENTNUM', how='left')# 2. Frequency
if 'Frequency' not in data.columns:
    frequency = data.groupby('CLIENTNUM')['Total_Trans_Ct'].sum().reset_index()
    frequency.rename(columns={'Total_Trans_Ct': 'Frequency'}, inplace=True)
    data = pd.merge(data, frequency, on='CLIENTNUM', how='left')

# 3. Monetary
if 'Monetary' not in data.columns:
    monetary = data.groupby('CLIENTNUM')['Total_Trans_Amt'].sum().reset_index()
    monetary.rename(columns={'Total_Trans_Amt': 'Monetary'}, inplace=True)
    data = pd.merge(data, monetary, on='CLIENTNUM', how='left')# 2. Frequency
if 'Frequency' not in data.columns:
    frequency = data.groupby('CLIENTNUM')['Total_Trans_Ct'].sum().reset_index()
    frequency.rename(columns={'Total_Trans_Ct': 'Frequency'}, inplace=True)
    data = pd.merge(data, frequency, on='CLIENTNUM', how='left')

# 3. Monetary
if 'Monetary' not in data.columns:
    monetary = data.groupby('CLIENTNUM')['Total_Trans_Amt'].sum().reset_index()
    monetary.rename(columns={'Total_Trans_Amt': 'Monetary'}, inplace=True)
    data = pd.merge(data, monetary, on='CLIENTNUM', how='left')# 2. Frequency
if 'Frequency' not in data.columns:
    frequency = data.groupby('CLIENTNUM')['Total_Trans_Ct'].sum().reset_index()
    frequency.rename(columns={'Total_Trans_Ct': 'Frequency'}, inplace=True)
    data = pd.merge(data, frequency, on='CLIENTNUM', how='left')

# 3. Monetary
if 'Monetary' not in data.columns:
    monetary = data.groupby('CLIENTNUM')['Total_Trans_Amt'].sum().reset_index()
    monetary.rename(columns={'Total_Trans_Amt': 'Monetary'}, inplace=True)
    data = pd.merge(data, monetary, on='CLIENTNUM', how='left')# 2. Frequency
if 'Frequency' not in data.columns:
    frequency = data.groupby('CLIENTNUM')['Total_Trans_Ct'].sum().reset_index()
    frequency.rename(columns={'Total_Trans_Ct': 'Frequency'}, inplace=True)
    data = pd.merge(data, frequency, on='CLIENTNUM', how='left')

# 3. Monetary
if 'Monetary' not in data.columns:
    monetary = data.groupby('CLIENTNUM')['Total_Trans_Amt'].sum().reset_index()
    monetary.rename(columns={'Total_Trans_Amt': 'Monetary'}, inplace=True)
    data = pd.merge(data, monetary, on='CLIENTNUM', how='left')# 2. Frequency
if 'Frequency' not in data.columns:
    frequency = data.groupby('CLIENTNUM')['Total_Trans_Ct'].sum().reset_index()
    frequency.rename(columns={'Total_Trans_Ct': 'Frequency'}, inplace=True)
    data = pd.merge(data, frequency, on='CLIENTNUM', how='left')

# 3. Monetary
if 'Monetary' not in data.columns:
    monetary = data.groupby('CLIENTNUM')['Total_Trans_Amt'].sum().reset_index()
    monetary.rename(columns={'Total_Trans_Amt': 'Monetary'}, inplace=True)
    data = pd.merge(data, monetary, on='CLIENTNUM', how='left')
print(data.head())
# Add the original cluster label back
data['Cluster_Label_Original_Data'] = data['Cluster_Label_Original_Data']
print(data.columns.tolist())
# Save the updated dataframe to a new CSV file
data.to_csv('bank_churners_rfm_clustered.csv', index=False)

X = data[['Recency', 'Frequency', 'Monetary', 'R_quartile', 'F_quartile', 'M_quartile', 'RFM_Score', 'Status', 'Customer_Value', 'Customer_Age', 'Dependent_count', 'Gender', 'Education_Level', 'Marital_Status', 'Income_Category', 'Card_Category', 'Months_on_book', 'Total_Relationship_Count', 'Months_Inactive_12_mon', 'Contacts_Count_12_mon', 'Credit_Limit', 'Total_Revolving_Bal', 'Avg_Open_To_Buy', 'Total_Amt_Chng_Q4_Q1', 'Total_Trans_Amt', 'Total_Trans_Ct', 'Total_Ct_Chng_Q4_Q1', 'Avg_Utilization_Ratio']].copy()
y = data['Attrition_Flag']
categorical_cols = X.select_dtypes(include='object').columns
X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)

print(X.head())
print(y.head())
print(data['Monetary'].value_counts())



categorical_cols = X.select_dtypes(include='object').columns
X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)

print(X.head())
print(y.head())
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)
print("y_train shape:", y_train.shape)
print("y_test shape:", y_test.shape)
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, pos_label='Attrited Customer')
recall = recall_score(y_test, y_pred, pos_label='Attrited Customer')
f1 = f1_score(y_test, y_pred, pos_label='Attrited Customer')

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)

print(data.columns.tolist())
joblib.dump(model, "model_bank_churners_rfm.pkl")


# Save the model
joblib.dump(model, "model_bank_churners_rfm.pkl")

# Save the column names used in training
joblib.dump(X_train.columns, "model_columns.pkl")

print("✅ model_bank_churners_rfm.pkl and model_columns.pkl saved successfully.")
