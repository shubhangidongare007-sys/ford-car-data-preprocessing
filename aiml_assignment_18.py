import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
import matplotlib

matplotlib.use('TkAgg')

# =====================================================================
# Q1. Data Loading & Initial Analysis
# =====================================================================
df = pd.read_csv('ford_car_dataset.csv', sep=None, engine='python')

print("--- Q1: First 10 Rows ---")
print(df.head(10))

print("\n--- Q1: Last 5 Rows ---")
print(df.tail(5))

print(f"\n--- Q1: Dataset Shape ---\nRows: {df.shape}, Columns: {df.shape}")

print("\n--- Q1: Column Data Types ---")
print(df.dtypes)

"""
Q1 Comments & Observations:
- The dataset contains a mix of categorical (object) and numeric (int64/float64) features.
- Initial structural analysis confirms the shape and boundary rows loaded correctly.
"""

# =====================================================================
# Q2. Missing & Duplicate Values
# =====================================================================
print("\n--- Q2: Missing Values Per Column ---")
print(df.isnull().sum())

duplicate_count = df.duplicated().sum()
print(f"\n--- Q2: Duplicate Rows Found: {duplicate_count} ---")

if duplicate_count > 0:
    df = df.drop_duplicates()
    print("Duplicate rows have been successfully removed.")

"""
Q2 Comments & Summary:
- Missing values were evaluated for each feature column to ensure data completeness.
- All identical duplicate records were purged using drop_duplicates() to eliminate training bias.
"""

# =====================================================================
# Q3. Statistical Summary
# =====================================================================
print("\n--- Q3: Descriptive Statistical Summary ---")
print(df.describe())

key_cols = ['price', 'mileage', 'year']
print("\n--- Q3: Specific Metrics for Key Columns ---")
for col in key_cols:
    if col in df.columns:
        print(f"{col.upper()} -> Min: {df[col].min()}, Max: {df[col].max()}, Mean: {df[col].mean():.2f}, Median: {df[col].median()}")

# =====================================================================
# Q4. Histogram of Numeric Features
# =====================================================================
numeric_features = [col for col in ['price', 'mileage', 'year', 'engineSize'] if col in df.columns]

plt.figure(figsize=(12, 8))
for i, col in enumerate(numeric_features, 1):
    plt.subplot(2, 2, i)
    sns.histplot(df[col], kde=True, color='skyblue')
    plt.title(f'Distribution of {col.capitalize()}')
plt.tight_layout()
plt.show()

"""
Q4 Comments & Analysis:
- Target variables like price and usage attributes like mileage generally show right-skewed distributions.
- The manufacturing year feature typically displays a left-skewed trend toward newer vehicle models.
"""

# =====================================================================
# Q5. Count Plots of Categorical Features
# =====================================================================
categorical_features = [col for col in ['fuelType', 'transmission'] if col in df.columns]

plt.figure(figsize=(12, 5))
for i, col in enumerate(categorical_features, 1):
    plt.subplot(1, 2, i)
    sns.countplot(data=df, x=col, order=df[col].value_counts().index, palette='viridis')
    plt.title(f'Market Share Count of {col.capitalize()}')
    plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

"""
Q5 Insights about Market Trends:
- Production frequencies favor standard conventional engine options heavily over alternative energy variants.
- Market distribution demonstrates higher listing volumes for standard manual or semi-automatic systems.
"""

# =====================================================================
# Q6. Correlation Heatmap
# =====================================================================
plt.figure(figsize=(8, 6))
numeric_df = df.select_dtypes(include=[np.number])
sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
plt.title('Correlation Matrix Heatmap')
plt.show()

"""
Q6 Observations:
- Strong direct relationships exist between vehicle freshness (year) and value retention (price).
- Strong inverse associations are clearly marked between accumulation metrics (mileage) and valuation.
"""

# =====================================================================
# Q7. Feature Identification
# =====================================================================
"""
Q7 Answer for Documentation:
- Independent Features (Input Features): model, year, transmission, mileage, fuelType, tax, mpg, engineSize
- Dependent Feature (Output/Target Feature): price

Reasoning: 
The 'price' of a vehicle acts as the target variable because its actual value depends on 
the collective condition, age, usage history, and structural properties represented by the input features.
"""

# =====================================================================
# Q8. Encoding Categorical Variables
# =====================================================================
cols_to_encode = [col for col in ['fuelType', 'transmission'] if col in df.columns]

print("\n--- Q8: Sample Data Before One-Hot Encoding ---")
print(df[cols_to_encode].head(3))

df_encoded = pd.get_dummies(df, columns=cols_to_encode, drop_first=True)

print("\n--- Q8: Sample Data After One-Hot Encoding ---")
encoded_cols = [col for col in df_encoded.columns if any(cat in col for cat in cols_to_encode)]
print(df_encoded[encoded_cols].head(3))

# =====================================================================
# Q9. Feature Scaling
# =====================================================================
scaler = StandardScaler()
num_scale_targets = [col for col in ['year', 'mileage', 'tax', 'mpg', 'engineSize'] if col in df_encoded.columns]

df_scaled = df_encoded.copy()
df_scaled[num_scale_targets] = scaler.fit_transform(df_scaled[num_scale_targets])

print("\n--- Q9: First 5 Rows of Standard Scaled Numeric Data ---")
print(df_scaled[num_scale_targets].head())

# =====================================================================
# Q10. Mini Project - Preprocessing Pipeline
# =====================================================================
def execute_preprocessing_pipeline(file_path):
    print("\n--- Q10: Executing Integrated Preprocessing Pipeline ---")
    data = pd.read_csv(file_path, sep=None, engine='python')
    data = data.drop_duplicates()
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    if 'price' in data.columns:
        sns.histplot(data['price'], kde=True, ax=axes[0], color='green')
        axes[0].set_title('Pipeline Output: Price Check')
    
    numeric_only = data.select_dtypes(include=[np.number])
    sns.heatmap(numeric_only.corr(), annot=False, cmap='magma', ax=axes[1])
    axes[1].set_title('Pipeline Output: Feature Maps')
    plt.tight_layout()
    plt.show()
    
    target_col = 'price'
    X = data.drop(columns=[target_col])
    y = data[target_col]
    
    cat_cols = X.select_dtypes(include=['object']).columns.tolist()
    X_processed = pd.get_dummies(X, columns=cat_cols, drop_first=True)
    
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    pipeline_scaler = StandardScaler()
    X_processed[num_cols] = pipeline_scaler.fit_transform(X_processed[num_cols])
    
    print("--- Preprocessing Pipeline Execution Complete ---")
    print(f"Final Input Matrix Dimensions: {X_processed.shape}")
    return X_processed, y

X_final, y_final = execute_preprocessing_pipeline('ford_car_dataset.csv')








