import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ==========================================
# Student Performance Predictor
# ==========================================

print("=" * 55)
print("       STUDENT PERFORMANCE PREDICTOR")
print("=" * 55)


# ==========================================
# 1. Create Dataset
# ==========================================

data = {
    "study_hours": [
        1, 2, 3, 4, 5,
        6, 7, 8, 9, 10,
        2, 3, 5, 7, 8,
        4, 6, 9, 10, 1
    ],

    "attendance": [
        55, 60, 65, 70, 75,
        80, 85, 90, 95, 98,
        62, 68, 78, 88, 92,
        72, 83, 96, 99, 50
    ],

    "previous_score": [
        8, 9, 10, 11, 12,
        13, 14, 15, 17, 18,
        9, 10, 13, 15, 16,
        11, 14, 17, 19, 7
    ],

    "assignments": [
        4, 5, 5, 6, 6,
        7, 7, 8, 9, 10,
        5, 6, 7, 8, 9,
        6, 8, 9, 10, 3
    ],

    "sleep_hours": [
        5, 5, 6, 6, 7,
        7, 7, 8, 8, 8,
        5, 6, 7, 7, 8,
        6, 7, 8, 8, 5
    ],

    "final_score": [
        8.5, 9.2, 10.1, 11.3, 12.4,
        13.5, 14.2, 15.5, 17.0, 18.5,
        9.4, 10.5, 13.0, 15.2, 16.4,
        11.7, 14.5, 17.2, 19.0, 7.8
    ]
}

df = pd.DataFrame(data)

print("\n📊 Dataset:")
print(df)


# ==========================================
# 2. Features & Target
# ==========================================

X = df[
    [
        "study_hours",
        "attendance",
        "previous_score",
        "assignments",
        "sleep_hours"
    ]
]

y = df["final_score"]


# ==========================================
# 3. Train / Test Split
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


print("\n📚 Training samples:", len(X_train))
print("🧪 Testing samples:", len(X_test))


# ==========================================
# 4. Create Model
# ==========================================

model = LinearRegression()


# ==========================================
# 5. Train Model
# ==========================================

model.fit(X_train, y_train)

print("\n🧠 Model trained successfully!")


# ==========================================
# 6. Prediction
# ==========================================

predictions = model.predict(X_test)


# ==========================================
# 7. Evaluation
# ==========================================

mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, predictions)

print("\n" + "=" * 55)
print("              MODEL EVALUATION")
print("=" * 55)

print(f"MAE  : {mae:.2f}")
print(f"MSE  : {mse:.2f}")
print(f"RMSE : {rmse:.2f}")
print(f"R²   : {r2:.2f}")


# ==========================================
# 8. Compare Actual vs Predicted
# ==========================================

results = pd.DataFrame({
    "Actual Score": y_test.values,
    "Predicted Score": predictions
})

print("\n📈 Predictions:")
print(results)


# ==========================================
# 9. Visualization
# ==========================================

plt.figure(figsize=(8, 6))

plt.scatter(
    y_test,
    predictions,
    s=100
)

plt.xlabel("Actual Score")
plt.ylabel("Predicted Score")

plt.title("Actual vs Predicted Student Scores")

plt.grid(True)

plt.show()


# ==========================================
# 10. Custom Prediction
# ==========================================

print("\n" + "=" * 55)
print("             CUSTOM PREDICTION")
print("=" * 55)

study_hours = float(input("📚 Study hours: "))
attendance = float(input("📅 Attendance (%): "))
previous_score = float(input("📊 Previous score: "))
assignments = float(input("📝 Assignment score: "))
sleep_hours = float(input("😴 Sleep hours: "))


student = pd.DataFrame({
    "study_hours": [study_hours],
    "attendance": [attendance],
    "previous_score": [previous_score],
    "assignments": [assignments],
    "sleep_hours": [sleep_hours]
})


predicted_score = model.predict(student)[0]

# Keep score between 0 and 20
predicted_score = max(0, min(20, predicted_score))


print("\n" + "=" * 55)

print(
    f"🎯 Predicted Final Score: "
    f"{predicted_score:.2f} / 20"
)

if predicted_score >= 10:
    print("✅ Prediction: PASS")
else:
    print("❌ Prediction: FAIL")

print("=" * 55)