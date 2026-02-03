import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns

data = pd.read_csv("NBA/Player Per Game.csv")

#Combine per-season stats to per-career averages
stats_cols = [
    'pts_per_game', 'ast_per_game', 'trb_per_game',
    'stl_per_game', 'blk_per_game', 'tov_per_game',
    'mp_per_game', 'x3p_per_game'
]

career_stats = data.groupby(['player', 'player_id'], as_index=False)[stats_cols].mean()
career_stats.fillna(0, inplace=True)
career_stats = career_stats[career_stats['mp_per_game'] > 10]

#Scale features for clustering
X = career_stats[stats_cols]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

#Elbow method to determine k
inertia = []
K_range = range(1, 10)
for k in K_range:
    km = KMeans(n_clusters=k, random_state=42)
    km.fit(X_scaled)
    inertia.append(km.inertia_)

plt.figure(figsize=(8, 4))
plt.plot(K_range, inertia, marker='o')
plt.xlabel('Number of clusters (k)')
plt.ylabel('Inertia')
plt.title('Elbow Method for Optimal k')
plt.show()

#Apply KMeans
k = 4
kmeans = KMeans(n_clusters=k, random_state=42)
career_stats['cluster'] = kmeans.fit_predict(X_scaled)

#Map clusters
cluster_names = {
    0: "Replacement-level",
    1: "Two-Way Big",
    2: "Playmaker / Scorer",
    3: "3-and-D / Role Player"
}
career_stats['cluster_name'] = career_stats['cluster'].map(cluster_names)

#Cluster averages
cluster_avg = career_stats.groupby('cluster', sort=False)[stats_cols].mean().reset_index()
cluster_avg['cluster_name'] = cluster_avg['cluster'].map(cluster_names)
cols = ['cluster_name'] + stats_cols
cluster_avg = cluster_avg[cols]
print(cluster_avg)

#Sample players per cluster
print("\nSample Players by Cluster:\n")
for cluster_id in sorted(career_stats['cluster'].unique()):
    cluster_players = career_stats[career_stats['cluster'] == cluster_id]
    print(f"{cluster_names[cluster_id]} (Cluster {cluster_id}, n={cluster_players.shape[0]}):")
    print(cluster_players[['player'] + stats_cols].sample(5).to_string(index=False))
    print("\n")

#PCA for visualization
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)
career_stats['pca1'] = X_pca[:, 0]
career_stats['pca2'] = X_pca[:, 1]

plt.figure(figsize=(10, 6))
sns.scatterplot(
    data=career_stats,
    x='pca1',
    y='pca2',
    hue='cluster_name',
    palette='tab10',
    alpha=0.7
)
plt.title("NBA Player Career Per-Game Clusters (PCA 2D Projection)")
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.legend(title="Cluster", bbox_to_anchor=(1.05, 1), loc='upper left')
plt.show()
