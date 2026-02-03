import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns

data = pd.read_csv("NBA/Player Per Game.csv")
stats_cols = [
    'pts_per_game', 'ast_per_game', 'trb_per_game',
    'stl_per_game', 'blk_per_game', 'tov_per_game',
    'mp_per_game', 'x3p_per_game'
]

career_stats = data.groupby(['player', 'player_id'], as_index=False)[stats_cols].mean()
career_stats.fillna(0, inplace=True)
career_stats = career_stats[career_stats['mp_per_game'] > 10]

#clusters
X_all = career_stats[stats_cols]
scaler_all = StandardScaler()
X_scaled_all = scaler_all.fit_transform(X_all)

kmeans_all = KMeans(n_clusters=4, random_state=42)
career_stats['cluster'] = kmeans_all.fit_predict(X_scaled_all)

#Map clusters to names
cluster_names = {
    0: "Replacement-level",
    1: "Two-Way Big",
    2: "Playmaker / Scorer",
    3: "3-and-D / Role Player"
}
career_stats['cluster_name'] = career_stats['cluster'].map(cluster_names)

#Filter Playmaker / Scorer cluster
playmakers = career_stats[career_stats['cluster_name'] == "Playmaker / Scorer"].copy()

#Scale features for sub-clustering
X = playmakers[stats_cols]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

#KMeans for sub-clusters
k = 4
kmeans = KMeans(n_clusters=k, random_state=42)
playmakers['sub_cluster'] = kmeans.fit_predict(X_scaled)

#Map sub-cluster numbers to labels
sub_cluster_names = {
    0: "Balanced Scorer / Lower Level Scorer",
    1: "Secondary Scorer / 3PT Specialist",
    2: "Scoring Big / Post Players",
    3: "Playmaking Scorer / Point Guard"
}
playmakers['sub_cluster_name'] = playmakers['sub_cluster'].map(sub_cluster_names)

#Sub-cluster averages
cluster_avg = playmakers.groupby('sub_cluster_name', sort=False)[stats_cols].mean().reset_index()
cluster_avg = cluster_avg[['sub_cluster_name'] + stats_cols]
print("Playmaker / Scorer Sub-Cluster Career Stats Averages:\n")
print(cluster_avg)

#Sample players per sub-cluster
print("\nSample Players by Sub-Cluster:\n")
for sub_name in playmakers['sub_cluster_name'].unique():
    cluster_players = playmakers[playmakers['sub_cluster_name'] == sub_name]
    print(f"{sub_name} (n={cluster_players.shape[0]}):")
    print(cluster_players[['player'] + stats_cols].sample(5).to_string(index=False))
    print("\n")

#PCA for visualization
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)
playmakers['pca1'] = X_pca[:, 0]
playmakers['pca2'] = X_pca[:, 1]

plt.figure(figsize=(10, 6))
sns.scatterplot(
    data=playmakers,
    x='pca1',
    y='pca2',
    hue='sub_cluster_name',
    palette='tab10',
    alpha=0.7
)
plt.title("Playmaker / Scorer Sub-Clusters (PCA 2D Projection)")
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.legend(title="Sub-Cluster", bbox_to_anchor=(1.05, 1), loc='upper left')
plt.show()
