"""
==============================================================
  Data Classification Using AI
  Orders Dataset — Predicting Order Status
==============================================================
  Target   : OrderStatus (5 classes)
  Models   : Decision Tree · Random Forest · KNN · Naive Bayes
  Dataset  : orders_dataset.csv (1,200 rows)

  Run:  python data_classification.py
  Requires: pip install pandas numpy matplotlib seaborn scikit-learn
==============================================================
"""

# ── Imports ───────────────────────────────────────────────────
import os
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay,
)

warnings.filterwarnings("ignore")
plt.rcParams["figure.figsize"] = (10, 6)
sns.set_theme(style="whitegrid", palette="Set2")

DATASET_PATH = "orders_dataset.csv"
PLOTS_DIR    = "plots"
os.makedirs(PLOTS_DIR, exist_ok=True)

# ── Helper ────────────────────────────────────────────────────
def save(fig, name):
    path = os.path.join(PLOTS_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  Saved → {path}")

def section(title):
    bar = "=" * 60
    print(f"\n{bar}\n  {title}\n{bar}")

