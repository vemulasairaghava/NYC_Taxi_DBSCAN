import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score

st.set_page_config(page_title="NYC Taxi DBSCAN", layout="wide")

st.title("🚕 NYC Taxi Pickup Clustering using DBSCAN")

st.write("Upload NYC Taxi CSV File (Only first 100,000 rows will be used for performance)")

# File uploader
uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])

if uploaded_file is not None:

    # Load only first 100k rows
    df = pd.read_csv(uploaded_file, nrows=100000)

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    # Check required columns
    if 'pickup_latitude' in df.columns and 'pickup_longitude' in df.columns:

        X = df[['pickup_latitude', 'pickup_longitude']].dropna().copy()

        # Scaling
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        st.subheader("DBSCAN Parameters")

        col1, col2 = st.columns(2)

        with col1:
            eps = st.slider("Select eps", 0.1, 1.0, 0.3, 0.1)

        with col2:
            min_samples = st.slider("Select min_samples", 3, 20, 5)

        if st.button("Run DBSCAN"):

            db = DBSCAN(eps=eps, min_samples=min_samples)
            labels = db.fit_predict(X_scaled)

            # Evaluation
            n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
            n_noise = list(labels).count(-1)
            noise_ratio = n_noise / len(labels)

            st.subheader("Cluster Evaluation")

            st.write("Number of clusters (excluding noise):", n_clusters)
            st.write("Number of noise points:", n_noise)
            st.write("Noise ratio:", round(noise_ratio, 4))

            # Silhouette Score
            mask = labels != -1

            if len(set(labels[mask])) > 1:
                score = silhouette_score(X_scaled[mask], labels[mask])
                st.write("Silhouette Score:", round(score, 4))
            else:
                st.write("Silhouette Score: Not Applicable")

            # Visualization
            st.subheader("Cluster Visualization")

            fig, ax = plt.subplots(figsize=(8,6))

            unique_labels = set(labels)

            for label in unique_labels:
                if label == -1:
                    ax.scatter(
                        X[labels == label]['pickup_longitude'],
                        X[labels == label]['pickup_latitude'],
                        s=3,
                        label="Noise"
                    )
                else:
                    ax.scatter(
                        X[labels == label]['pickup_longitude'],
                        X[labels == label]['pickup_latitude'],
                        s=3,
                        label=f"Cluster {label}"
                    )

            ax.set_xlabel("Longitude")
            ax.set_ylabel("Latitude")
            ax.set_title("NYC Taxi Pickup Clusters")
            ax.legend()

            st.pyplot(fig)

    else:
        st.error("Required columns: pickup_latitude and pickup_longitude not found.")
