import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

# Load Dataset
df = pd.read_csv("Advertising.csv")

print(df.head())

# Remove unnamed column if exists
if 'Unnamed: 0' in df.columns:
    df.drop('Unnamed: 0', axis=1, inplace=True)

# Features
X = df[['TV', 'Radio', 'Newspaper']]

# Target
y = df['Sales']

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Model
model = LinearRegression()

model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

print("\nR2 SCORE")
print(r2_score(y_test, y_pred))

print("\nMAE")
print(mean_absolute_error(y_test, y_pred))

print("\nMSE")
print(mean_squared_error(y_test, y_pred))

print("\nFIRST 10 PREDICTIONS")

results = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": y_pred
})

print(results.head(10))