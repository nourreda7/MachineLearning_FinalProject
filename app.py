import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler

from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score



st.set_page_config(
    page_title="Water Quality ML Project",
    layout="wide"
)



st.title("💧 Water Quality Classification")
st.write("Machine Learning Models Comparison")



df = pd.read_csv("water_potability.csv")


st.subheader("Dataset Preview")

st.dataframe(df.head())



df.fillna(df.mean(), inplace=True)

X = df.drop("Potability", axis=1)
y = df["Potability"]

\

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
            "n_neighbors": [5, 7],
            "weights": ["uniform", "distance"]
        }
    },

    "SVM": {
        "model": SVC(random_state=42),
        "params": {
            "C": [1, 10],
            "kernel": ["rbf"]
        }
    },

    "Decision Tree": {
        "model": DecisionTreeClassifier(random_state=42),
        "params": {
            "max_depth": [5, 10]
        }
    },

    "Random Forest": {
        "model": RandomForestClassifier(random_state=42),
        "params": {
            "n_estimators": [50, 100]
        }
    }
}


if st.button(" Train Models"):

    results = []

    progress = st.progress(0)

    for i, (model_name, config) in enumerate(models_config.items()):

        st.write(f"Training {model_name}...")

        gs = GridSearchCV(
            config["model"],
            config["params"],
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
            "Accuracy": round(acc, 4),
            "Best Params": str(gs.best_params_)
        })

        progress.progress((i + 1) / len(models_config))


    results_df = pd.DataFrame(results)

    st.subheader("Results")

    st.dataframe(results_df)


    best_model_row = results_df.loc[
        results_df["Accuracy"].idxmax()
    ]

    st.success(
        f"Best Model: {best_model_row['Model']} "
        f"with Accuracy = {best_model_row['Accuracy']}"
    )

    st.subheader(" Accuracy Comparison")

    st.bar_chart(
        results_df.set_index("Model")["Accuracy"]
    )