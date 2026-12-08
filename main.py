import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Load dataset
df = pd.read_csv("titanic.csv")

# Data cleaning
df["age"] = df["age"].fillna(df["age"].median())
df["embarked"] = df["embarked"].fillna(df["embarked"].mode()[0])

df = df.drop(columns=[
    "deck", "alive", "class", "who",
    "adult_male", "embark_town"
], errors="ignore")

# Features and target
X = df.drop("survived", axis=1)
y = df["survived"]

# Convert categorical columns to numeric
X = pd.get_dummies(X, drop_first=True)

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Create model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train model
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Model trained successfully!")
print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)
print("Accuracy:", accuracy)
print("Accuracy Percentage:", accuracy * 100, "%")

# Model Evaluation

print("\nModel Evaluation Results")

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# Cross Validation

cv_scores = cross_val_score(
    model,
    X,
    y,
    cv=5,
    scoring="accuracy"
)

print("\nCross Validation Results:")
print("Individual Scores:", cv_scores)
print("Average CV Accuracy:", cv_scores.mean())
print("CV Accuracy Percentage:", cv_scores.mean() * 100, "%")


# Graph 1: Model Accuracy

plt.figure(figsize=(7, 5))

plt.bar(
    ["Test Accuracy", "Cross Validation"],
    [accuracy * 100, cv_scores.mean() * 100]
)

plt.title("Random Forest Model Accuracy")
plt.ylabel("Accuracy Percentage")
plt.ylim(0, 100)

plt.savefig("accuracy_graph.png")
plt.show()


# Graph 2: Feature Importance

importance = pd.Series(
    model.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

plt.figure(figsize=(9, 5))

importance.plot(kind="bar")

plt.title("Feature Importance")
plt.ylabel("Importance Score")
plt.xlabel("Features")
plt.xticks(rotation=45)

plt.tight_layout()
plt.savefig("feature_importance.png")
plt.show()

print("Both graphs saved successfully!")


