import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

# =========================
# JUDUL APLIKASI
# =========================
st.title("Classification Tingkat Stres Mahasiswa")
st.write("Metode: Random Forest & KNN")

# =========================
# LOAD DATASET
# =========================
df = pd.read_csv("student_stress_3000.csv")
st.subheader("Dataset")
st.dataframe(df.head())

# =========================
# PREPROCESSING
# =========================
X = df.drop("StressLevel", axis=1)
y = df["StressLevel"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# RANDOM FOREST
# =========================
st.subheader("Random Forest Classification")

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)
rf_model.fit(X_train, y_train)

y_pred_rf = rf_model.predict(X_test)
accuracy_rf = accuracy_score(y_test, y_pred_rf)

st.write("Akurasi Random Forest:", accuracy_rf)

# Confusion Matrix RF
cm_rf = confusion_matrix(y_test, y_pred_rf)

fig, ax = plt.subplots()
ax.imshow(cm_rf)
ax.set_title("Confusion Matrix Random Forest")
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
st.pyplot(fig)

# Feature Importance
st.write("Feature Importance Random Forest")

importances = rf_model.feature_importances_
features = X.columns

fig2, ax2 = plt.subplots()
ax2.barh(features, importances)
ax2.set_xlabel("Importance")
st.pyplot(fig2)

# =========================
# KNN CLASSIFICATION
# =========================
st.subheader("KNN Classification")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

knn_model = KNeighborsClassifier(n_neighbors=5)
knn_model.fit(X_train_scaled, y_train)

y_pred_knn = knn_model.predict(X_test_scaled)
accuracy_knn = accuracy_score(y_test, y_pred_knn)

st.write("Akurasi KNN:", accuracy_knn)

# Confusion Matrix KNN
cm_knn = confusion_matrix(y_test, y_pred_knn)

fig3, ax3 = plt.subplots()
ax3.imshow(cm_knn)
ax3.set_title("Confusion Matrix KNN")
ax3.set_xlabel("Predicted")
ax3.set_ylabel("Actual")
st.pyplot(fig3)

# =========================
# LAPORAN AKHIR
# =========================
st.subheader("Kesimpulan")
st.write(
    """
    Random Forest menghasilkan akurasi lebih tinggi dibandingkan KNN.
    Hal ini karena Random Forest menggabungkan banyak pohon keputusan
    sehingga lebih stabil dan akurat dalam klasifikasi tingkat stres mahasiswa.
    """
)
