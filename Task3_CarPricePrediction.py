import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Load Dataset
df = pd.read_csv("car data.csv")

print(df.head())

# Convert categorical variables
df = pd.get_dummies(df, drop_first=True)

# Target Variable
X = df.drop("Selling_Price", axis=1)
y = df["Selling_Price"]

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

# Evaluation
print("\nR2 Score")
print(r2_score(y_test, y_pred))

print("\nMAE")
print(mean_absolute_error(y_test, y_pred))

print("\nMSE")
print(mean_squared_error(y_test, y_pred))