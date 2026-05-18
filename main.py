import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler

from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


mlflow.set_tracking_uri("file:./mlruns")

mlflow.set_experiment("Water_Quality_Classification")


print("Loading Water Quality data...")

df = pd.read_csv("water_potability.csv")


print("Cleaning data...")

df.fillna(df.mean(), inplace=True)

X = df.drop("Potability", axis=1)
y = df["Potability"]


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


models_config = {
    "KNN": {
        "model": KNeighborsClassifier(),
        "params": {
            "n_neighbors": [5, 7, 9],
            "weights": ["uniform", "distance"]
        }
    },

    "SVM": {
        "model": SVC(random_state=42),
        "params": {
            "C": [0.1, 1, 10],
            "kernel": ["rbf"]
        }
    },

    "Decision Tree": {
        "model": DecisionTreeClassifier(random_state=42),
        "params": {
            "max_depth": [5, 10, 15],
            "min_samples_split": [2, 5]
        }
    },

    "Random Forest": {
        "model": RandomForestClassifier(random_state=42),
        "params": {
            "n_estimators": [50, 100],
            "max_depth": [10, 15]
        }
    }
}


print("Starting training with GridSearchCV and MLflow logging...\n")

results = []

for model_name, config in models_config.items():

    with mlflow.start_run(run_name=model_name):

        print(f"Training {model_name}...")

       
        gs = GridSearchCV(
            estimator=config["model"],
            param_grid=config["params"],
            cv=5,
            scoring="accuracy",
            n_jobs=-1
        )

        gs.fit(X_train_scaled, y_train)


        best_model = gs.best_estimator_


        y_pred = best_model.predict(X_test_scaled)
        acc = accuracy_score(y_test, y_pred)


        results.append({
            "Model": model_name,
            "Accuracy": acc,
            "Best Params": gs.best_params_
        })

     
        print(f"Best Params: {gs.best_params_}")
        print(f"Accuracy: {acc:.4f}\n")

        print("Classification Report:")
        print(classification_report(y_test, y_pred))

        print("Confusion Matrix:")
        print(confusion_matrix(y_test, y_pred))
        print("-" * 50)

        mlflow.log_params(gs.best_params_)


        mlflow.log_metric("accuracy", acc)


        mlflow.sklearn.log_model(
            sk_model=best_model,
            name=f"{model_name}_model"
        )


print("\n========== FINAL RESULTS ==========\n")

results_df = pd.DataFrame(results)

print(results_df)

best_model_row = results_df.loc[
    results_df["Accuracy"].idxmax()
]

print("\nBest Model:")
print(best_model_row)

print("\nFinished Successfully!")

print("\nRun the following command to open MLflow UI:")
print("mlflow ui")

print("\nThen open:")
print("http://127.0.0.1:5000")