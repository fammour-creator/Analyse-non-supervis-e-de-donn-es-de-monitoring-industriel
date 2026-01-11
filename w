# TP : Apprentissage non supervisé
# Dataset : Industrial Equipment Monitoring Dataset (Kaggle)
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE

# Chargement du dataset (UPLOAD AUTOMATIQUE - COLAB)
from google.colab import files

print("Veuillez uploader le fichier CSV du dataset :")
uploaded = files.upload()

# Récupérer automatiquement le nom du fichier
filename = list(uploaded.keys())[0]
print(f"Fichier chargé : {filename}")

df = pd.read_csv(filename)
# Séparation de la variable faulty
y_faulty = df["faulty"]
X = df.drop(columns=["faulty"])
# Encodage des variables catégorielles
encoder = LabelEncoder()
X["equipment_type"] = encoder.fit_transform(X["equipment_type"])
X["location"] = encoder.fit_transform(X["location"])
# Normalisation des données
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
#  Réduction de dimension (PCA)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
print("Variance expliquée par les composantes PCA :")
print(pca.explained_variance_ratio_)
# 7Clustering K-means
kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X_pca)
df["cluster"] = clusters

#  Visualisation PCA (sans clusters)
plt.figure(figsize=(8,6))
plt.scatter(X_pca[:,0], X_pca[:,1], alpha=0.6)
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("Projection PCA des données industrielles")
plt.grid(True)
plt.show()
# 9. Visualisation PCA + clusters
plt.figure(figsize=(8,6))
plt.scatter(X_pca[:,0], X_pca[:,1], c=clusters, cmap="viridis", alpha=0.7)
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("Clustering K-means après PCA")
plt.colorbar(label="Cluster")
plt.grid(True)
plt.show()
#  Analyse a posteriori avec faulty
plt.figure(figsize=(8,6))
plt.scatter(X_pca[:,0], X_pca[:,1], c=y_faulty, cmap="coolwarm", alpha=0.7)
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("Analyse a posteriori selon l’état faulty")
plt.colorbar(label="Faulty")
plt.grid(True)
plt.show()

print("Tableau de comparaison cluster / faulty :")
print(pd.crosstab(df["cluster"], y_faulty))
# t-SNE (visualisation complémentaire)
tsne = TSNE(n_components=2, random_state=42, perplexity=30)
X_tsne = tsne.fit_transform(X_scaled)

plt.figure(figsize=(8,6))
plt.scatter(X_tsne[:,0], X_tsne[:,1], c=clusters, cmap="plasma", alpha=0.7)
plt.xlabel("t-SNE 1")
plt.ylabel("t-SNE 2")
plt.title("Visualisation t-SNE des clusters")
plt.colorbar(label="Cluster")
plt.grid(True)
plt.show()

print("TP AMMOUR Fadia")
