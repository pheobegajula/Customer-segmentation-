import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

st.set_page_config(page_title="Smart Customer Segmentation", page_icon="🛍️", layout="wide")

st.title("🛍️ Smart Customer Segmentation")
st.caption("K-Means Clustering • Machine Learning • Personalized Marketing")

with st.sidebar:
    st.header("⚙️ Settings")
    uploaded = st.file_uploader("Upload customer CSV", type=["csv"])
    k = st.slider("Number of clusters (K)", 2, 8, 4)
    st.info("For the included sample dataset, K=4 is a good starting point.")

if uploaded is not None:
    data = pd.read_csv(uploaded)
else:
    data = pd.read_csv("sample_customers.csv")

st.subheader("1. Customer Dataset")
st.dataframe(data.head(10), use_container_width=True)

# Try common column names
aliases = {
    "Age": ["Age", "age"],
    "Annual_Income": ["Annual_Income", "Annual Income (k$)", "AnnualIncome", "Income"],
    "Spending_Score": ["Spending_Score", "Spending Score (1-100)", "SpendingScore", "Spending Score"],
    "Purchase_Frequency": ["Purchase_Frequency", "Purchase Frequency", "Frequency", "PurchaseFrequency"]
}

def find_col(options):
    for c in options:
        if c in data.columns:
            return c
    return None

age_col=find_col(aliases["Age"])
income_col=find_col(aliases["Annual_Income"])
score_col=find_col(aliases["Spending_Score"])
freq_col=find_col(aliases["Purchase_Frequency"])

required = [age_col, income_col, score_col, freq_col]
if any(c is None for c in required):
    st.error("CSV must contain Age, Annual Income, Spending Score, and Purchase Frequency columns.")
    st.stop()

features = data[[age_col, income_col, score_col, freq_col]].copy()
features.columns = ["Age","Annual_Income","Spending_Score","Purchase_Frequency"]
features = features.apply(pd.to_numeric, errors="coerce")
valid = features.notna().all(axis=1)

if not valid.all():
    data = data.loc[valid].reset_index(drop=True)
    features = features.loc[valid].reset_index(drop=True)

scaler = StandardScaler()
X = scaler.fit_transform(features)

# Elbow analysis
st.subheader("2. Find the Best Number of Clusters")
inertias=[]
silhouettes=[]
ks=range(2,9)
for kk in ks:
    model=KMeans(n_clusters=kk, random_state=42, n_init=10)
    labels=model.fit_predict(X)
    inertias.append(model.inertia_)
    silhouettes.append(silhouette_score(X, labels))

c1,c2=st.columns(2)
with c1:
    fig,ax=plt.subplots()
    ax.plot(list(ks), inertias, marker="o")
    ax.set_xlabel("K")
    ax.set_ylabel("Inertia")
    ax.set_title("Elbow Method")
    ax.grid(alpha=.25)
    st.pyplot(fig)
    plt.close(fig)
with c2:
    fig,ax=plt.subplots()
    ax.plot(list(ks), silhouettes, marker="o")
    ax.set_xlabel("K")
    ax.set_ylabel("Silhouette Score")
    ax.set_title("Silhouette Score")
    ax.grid(alpha=.25)
    st.pyplot(fig)
    plt.close(fig)

# Final clustering
model=KMeans(n_clusters=k, random_state=42, n_init=10)
labels=model.fit_predict(X)
result=data.copy()
result["Cluster"]=labels

# Cluster profiles
profile=features.copy()
profile["Cluster"]=labels
summary=profile.groupby("Cluster").mean(numeric_only=True).round(2)
summary["Customers"]=profile.groupby("Cluster").size()
summary=summary[["Customers","Age","Annual_Income","Spending_Score","Purchase_Frequency"]]

# Business-friendly names based on income/spending
centers = pd.DataFrame(scaler.inverse_transform(model.cluster_centers_), columns=features.columns)
names={}
for cluster,row in centers.iterrows():
    if row["Annual_Income"] >= features["Annual_Income"].median() and row["Spending_Score"] >= features["Spending_Score"].median():
        names[cluster]="High Value"
    elif row["Annual_Income"] >= features["Annual_Income"].median() and row["Spending_Score"] < features["Spending_Score"].median():
        names[cluster]="Potential / Careful Spenders"
    elif row["Annual_Income"] < features["Annual_Income"].median() and row["Spending_Score"] >= features["Spending_Score"].median():
        names[cluster]="Enthusiastic Spenders"
    else:
        names[cluster]="Budget / Low Engagement"

result["Segment"]=result["Cluster"].map(names)
summary["Segment"]=summary.index.map(names)

st.subheader("3. Customer Segments")
m1,m2,m3=st.columns(3)
m1.metric("Customers", len(result))
m2.metric("Clusters", k)
m3.metric("Silhouette Score", f"{silhouette_score(X, labels):.3f}")

c1,c2=st.columns(2)
with c1:
    fig,ax=plt.subplots()
    scatter=ax.scatter(features["Annual_Income"], features["Spending_Score"], c=labels, cmap="viridis", alpha=.75)
    ax.set_xlabel("Annual Income")
    ax.set_ylabel("Spending Score")
    ax.set_title("Customer Segments")
    st.pyplot(fig)
    plt.close(fig)

with c2:
    fig,ax=plt.subplots()
    counts=result["Segment"].value_counts()
    ax.bar(counts.index, counts.values)
    ax.set_ylabel("Customers")
    ax.set_title("Customers by Segment")
    ax.tick_params(axis="x", rotation=25)
    st.pyplot(fig)
    plt.close(fig)

st.dataframe(summary.reset_index(drop=True), use_container_width=True)

st.subheader("4. Business Recommendations")
recommendations = {
    "High Value":"Offer loyalty rewards, premium products, early access and personalized offers.",
    "Potential / Careful Spenders":"Use value bundles, limited-time discounts and product recommendations.",
    "Enthusiastic Spenders":"Promote new arrivals, cross-selling and personalized campaigns.",
    "Budget / Low Engagement":"Use affordable bundles, welcome-back campaigns and low-cost promotions."
}
for seg in summary["Segment"]:
    st.write(f"**{seg}:** {recommendations.get(seg, 'Create targeted offers based on cluster behavior.')}")

st.subheader("5. Download Segmented Customer Data")
csv=result.to_csv(index=False).encode("utf-8")
st.download_button("⬇️ Download CSV", csv, "segmented_customers.csv", "text/csv")

st.markdown("---")
st.caption("Academic project demo • K-Means Clustering with StandardScaler")
