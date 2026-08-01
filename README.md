# Smart Customer Segmentation Using K-Means Clustering

## 1. Project idea
This project groups customers into meaningful segments using **K-Means clustering**. The goal is to help a business understand customer behavior and create targeted marketing strategies.

## 2. Features used
- Age
- Annual Income
- Spending Score
- Purchase Frequency

## 3. Machine Learning workflow
1. Load customer data
2. Clean numeric data
3. Standardize features using `StandardScaler`
4. Test different values of K
5. Use the Elbow Method and Silhouette Score
6. Train K-Means
7. Assign every customer to a cluster
8. Visualize the segments
9. Generate business recommendations
10. Download the segmented data

## 4. Folder structure
```text
customer_segmentation_project/
├── app.py
├── sample_customers.csv
├── requirements.txt
└── README.md
```

## 5. Installation
Open Command Prompt / Terminal in this folder:

```bash
python -m venv venv
```

Windows:
```bash
venv\Scripts\activate
```

Then:
```bash
pip install -r requirements.txt
```

## 6. Run
```bash
streamlit run app.py
```

A browser window will open with the dashboard.

## 7. Dataset
The included `sample_customers.csv` is a synthetic dataset created for an academic demonstration. For a more realistic college submission, you can replace it with a public customer dataset as long as it has the required fields.

The app also accepts common column names such as:
- `Age`
- `Annual Income (k$)`
- `Spending Score (1-100)`
- `Purchase Frequency`

## 8. Viva explanation
**What is K-Means?**
K-Means is an unsupervised machine learning algorithm that divides data into K groups based on similarity.

**Why StandardScaler?**
The features have different numerical ranges. Scaling prevents a large-valued feature from dominating the distance calculation.

**Why Elbow Method?**
It helps select a suitable K by looking for the point where additional clusters give diminishing improvement in inertia.

**What is Silhouette Score?**
It measures how well-separated the clusters are. A higher value generally indicates better-defined clusters.

**Why is this useful?**
Businesses can target different customer groups with different products, discounts and loyalty strategies.
