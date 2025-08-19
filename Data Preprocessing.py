import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler

# 1. Load Dataset
data = pd.read_csv("telecom_churn_dataset.csv")
print(data.head())
print(data.info())
print(data.describe())

# 2. Drop unnecessary columns
data = data.drop("customerID", axis=1)

# 3. Handle categorical variables
categorical_cols = data.select_dtypes(include="object").columns.tolist()
categorical_cols.remove("Churn")  # target

for col in categorical_cols:
    data[col] = LabelEncoder().fit_transform(data[col])

# Encode target
data["Churn"] = LabelEncoder().fit_transform(data["Churn"])  # Yes=1, No=0

# 4. Scale numerical columns
num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
scaler = StandardScaler()
data[num_cols] = scaler.fit_transform(data[num_cols])

# 5. Exploratory Data Analysis (EDA)

# Churn distribution
sns.countplot(x="Churn", data=data)
plt.title("Churn Distribution")
plt.show()

# Correlation heatmap
plt.figure(figsize=(12,8))
sns.heatmap(data.corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# Feature distributions by churn
for col in num_cols:
    sns.boxplot(x="Churn", y=col, data=data)
    plt.title(f"{col} vs Churn")
    plt.show()

# Save preprocessed data for Person 2
data.to_csv("preprocessed_telecom_churn.csv", index=False)
print("Preprocessed data saved for modeling.")
