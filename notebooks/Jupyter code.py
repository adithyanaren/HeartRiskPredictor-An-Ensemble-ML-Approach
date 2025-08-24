# --- Imports ---
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import VotingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# --- Load dataset ---
df = pd.read_csv("heart_disease_risk_dataset_earlymed (1).csv")

# --- Split features and target ---
X = df.drop('Heart_Risk', axis=1)
y = df['Heart_Risk']

# --- Identify feature types ---
numeric_features = ['Age']
categorical_features = ['Gender']
binary_features = [col for col in X.columns if col not in numeric_features + categorical_features]

# --- Preprocessor ---
preprocessor = ColumnTransformer([
    ('num', StandardScaler(), numeric_features),
    ('cat', OneHotEncoder(drop='first'), categorical_features),
    ('binary', 'passthrough', binary_features)
])

# --- Split dataset ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- Models ---
logreg = LogisticRegression(max_iter=1000, random_state=42)
rf = RandomForestClassifier(n_estimators=100, random_state=42)
xgb = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)

# --- Voting ensemble ---
voting_clf = VotingClassifier(
    estimators=[('lr', logreg), ('rf', rf), ('xgb', xgb)],
    voting='soft')

# --- Pipelines ---
model_pipeline = Pipeline([('preprocessing', preprocessor), ('classifier', voting_clf)])
logreg_pipe = Pipeline([('preprocessing', preprocessor), ('classifier', logreg)])
rf_pipe = Pipeline([('preprocessing', preprocessor), ('classifier', rf)])
xgb_pipe = Pipeline([('preprocessing', preprocessor), ('classifier', xgb)])

# --- Train models ---
model_pipeline.fit(X_train, y_train)
logreg_pipe.fit(X_train, y_train)
rf_pipe.fit(X_train, y_train)
xgb_pipe.fit(X_train, y_train)

# --- Evaluate models ---
def evaluate_model(name, pipe):
    y_pred = pipe.predict(X_test)
    print(f"\n🔍 {name} Evaluation")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Classification Report:\n", classification_report(y_test, y_pred))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

evaluate_model("Logistic Regression", logreg_pipe)
evaluate_model("Random Forest", rf_pipe)
evaluate_model("XGBoost", xgb_pipe)
evaluate_model("Voting Ensemble", model_pipeline)

# --- Save models ---
joblib.dump(model_pipeline, 'ensemble_model.pkl')
joblib.dump(logreg_pipe, 'logreg_pipe.pkl')
joblib.dump(rf_pipe, 'rf_pipe.pkl')
joblib.dump(xgb_pipe, 'xgb_pipe.pkl')

# --- Accuracy Bar Chart ---
accuracies = {
    'Logistic Regression': accuracy_score(y_test, logreg_pipe.predict(X_test)),
    'Random Forest': accuracy_score(y_test, rf_pipe.predict(X_test)),
    'XGBoost': accuracy_score(y_test, xgb_pipe.predict(X_test)),
    'Ensemble (Voting)': accuracy_score(y_test, model_pipeline.predict(X_test))
}

plt.figure(figsize=(8, 5))
plt.bar(accuracies.keys(), accuracies.values(), edgecolor='black')
plt.ylabel("Accuracy")
plt.ylim(0.98, 1.0)
plt.title("Model Accuracy Comparison")
plt.xticks(rotation=15)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()

# --- Confusion Matrices ---
def plot_conf_matrix(name, true, pred):
    cm = confusion_matrix(true, pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"{name} - Confusion Matrix")
    plt.tight_layout()
    plt.show()

plot_conf_matrix("Logistic Regression", y_test, logreg_pipe.predict(X_test))
plot_conf_matrix("Random Forest", y_test, rf_pipe.predict(X_test))
plot_conf_matrix("XGBoost", y_test, xgb_pipe.predict(X_test))
plot_conf_matrix("Voting Ensemble", y_test, model_pipeline.predict(X_test))

# --- Manual User Input & Prediction ---
user_input = {}
for feature in binary_features:
    val = input(f"{feature} (0 = No, 1 = Yes): ").strip()
    user_input[feature] = int(val)

gender_input = input("Gender (Male/Female): ").strip().lower()
user_input['Gender'] = 1 if gender_input == 'male' else 0
user_input['Age'] = int(input("Age: "))

user_df = pd.DataFrame([user_input])

# --- Model selection ---
model_map = {
    'logreg': logreg_pipe,
    'rf': rf_pipe,
    'xgb': xgb_pipe,
    'ensemble': model_pipeline
}

print("\nAvailable models: logreg, rf, xgb, ensemble")
model_choice = input("Choose model: ").strip().lower()

if model_choice not in model_map:
    print("❌ Invalid model selected. Please use: logreg, rf, xgb, or ensemble.")
else:
    selected_model = model_map[model_choice]
    proba = selected_model.predict_proba(user_df)[0]
    prediction = selected_model.predict(user_df)[0]
    label_map = {0: "Low Risk", 1: "High Risk"}

    print(f"\n🧠 Prediction using {model_choice.upper()}: {label_map[prediction]}")
    print(f"🔍 Confidence: {proba[1]*100:.2f}% for High Risk, {proba[0]*100:.2f}% for Low Risk")

    # --- Confidence Bar Chart ---
    plt.figure(figsize=(6, 4))
    plt.bar(['Low Risk', 'High Risk'], proba, color=["#90ee90", "#ff6961"], edgecolor='black')
    plt.title(f"Prediction Confidence ({model_choice.upper()})")
    plt.ylabel("Probability")
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.show()

    # Bar chart for user-selected symptoms (0/1)
selected_features = {k: v for k, v in user_input.items() if k in binary_features}
plt.figure(figsize=(8, 5))
plt.barh(list(selected_features.keys()), list(selected_features.values()), color="#4682B4")
plt.xlabel("Presence (1=Yes, 0=No)")
plt.title("User-Selected Heart Disease Symptoms")
plt.tight_layout()
plt.show()

