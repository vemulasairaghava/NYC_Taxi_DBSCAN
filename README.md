# 🚕 NYC Taxi Pickup Clustering using DBSCAN

This project applies **DBSCAN (Density-Based Spatial Clustering of Applications with Noise)** 
to identify pickup hotspots in the NYC Taxi dataset.

The application is built using **Streamlit** and allows interactive parameter tuning.

---

## 📊 Problem Statement

NYC taxi pickups naturally form dense geographic zones such as:

- Manhattan business district
- JFK Airport
- LaGuardia Airport
- Brooklyn & Queens areas

The goal is to identify these clusters automatically using density-based clustering.

---

## 🧠 Algorithm Used

### DBSCAN

DBSCAN groups points based on density using:

- `eps` → neighborhood radius
- `min_samples` → minimum points to form dense region

Advantages:
- No need to predefine number of clusters
- Detects noise (outliers)
- Works well with spatial data

---

## ⚙️ Features of the App

- Upload CSV dataset
- Use first 100,000 records for performance
- Adjust `eps` and `min_samples` interactively
- View:
  - Number of clusters
  - Noise points
  - Noise ratio
  - Silhouette score
- Visualize pickup hotspots

---

## 🛠️ Tech Stack

- Python
- Streamlit
- Scikit-Learn
- Pandas
- Matplotlib

---

## ▶️ Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
