import numpy as np
import pandas as pd
import os
from pathlib import Path

def export_cluster_csv(label_path, order_path, output_csv="cluster_report.csv"):
    # 1. Check if input files exist
    if not os.path.exists(label_path) or not os.path.exists(order_path):
        print(f"Error: input files not found!\nLabels: {label_path}\nOrder list: {order_path}")
        return

    # 2. Load data
    print("Loading labels and path list...")
    labels = np.load(label_path)
    with open(order_path, "r") as f:
        paths = [line.strip() for line in f.readlines()]

    # 3. Length alignment check
    if len(labels) != len(paths):
        print(f"Warning: length mismatch! Labels ({len(labels)}) vs Paths ({len(paths)})")
        # Use the shorter length to avoid errors
        min_len = min(len(labels), len(paths))
        labels = labels[:min_len]
        paths = paths[:min_len]

    # 4. Build DataFrame
    print("Organizing data structure...")
    data = {
        "Index": np.arange(len(labels)),
        "Cluster_ID": labels,
        "Filename": [os.path.basename(p) for p in paths],
        "Full_Path": paths
    }
    
    df = pd.DataFrame(data)

    # 5. Sort so that samples from the same cluster are grouped together
    df = df.sort_values(by=["Cluster_ID", "Index"])

    # 6. Save CSV
    df.to_csv(output_csv, index=False, encoding="utf-8-sig")
    print(f"--- [Success] Cluster list saved to: {output_csv} ---")

    # 7. Automatic diagnostics: print statistics
    unique_clusters = df["Cluster_ID"].unique()
    print("Statistics:")
    print(f"- Total samples: {len(df)}")
    print(f"- Number of detected clusters: {len(unique_clusters)}")
    
    if len(unique_clusters) == 1:
        print(f"!!! Critical warning: all samples were assigned to a single cluster (ID: {unique_clusters[0]}).")
        print("This indicates that the clustering failed and must be re-run.")

if __name__ == "__main__":
    # Configure paths according to your directory structure
    LABEL_NPY = "./cluster_w/npca_128.npy"
    ORDER_TXT = "./cluster_w/npca_128.txt"
    
    export_cluster_csv(LABEL_NPY, ORDER_TXT)
