import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import classification_report
import joblib

# 1. Load dataset
data = pd.read_csv("stroke-data.csv")

# 2. Drop missing values
data = data.dropna()

# 3. Convert categorical columns to numbers
data = pd.get_dummies(data, drop_first=True)

# 4. Separate features (X) and target (y)
X = data.drop("stroke", axis=1)
y = data["stroke"]

# 5. Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 6. Train base RandomForest model
rf = RandomForestClassifier(random_state=42)

# 7. Wrap with calibration for better probability estimates
model = CalibratedClassifierCV(rf, cv=5, method='sigmoid')
model.fit(X_train, y_train)

# 8. Test model
y_pred = model.predict(X_test)
print(classification_report(y_test, y_pred))

# 9. Save calibrated model
joblib.dump(model, "stroke_model.pkl")
joblib.dump(list(X.columns), "model_columns.pkl")

print("Calibrated model trained and saved successfully!")
    