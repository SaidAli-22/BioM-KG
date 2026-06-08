import os
import json
from typing import List, Dict, Optional
from sklearn.cluster import KMeans
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

def cluster_triplets_util(
    triplets: List[Dict],
    max_clusters: int = 7,
    output_dir: Optional[str] = "outputs/inductive_reasoner/clusters",
    embedding_model: Optional[SentenceTransformer] = None,  # <-- objet ST déjà chargé
) -> List[List[Dict]]:
    """
    Clusters triplets into groups based on semantic similarity using sentence embeddings.
    Saves each input cluster to a file in the output_dir.
    """
    if not triplets:
        print("⚠️ No triplets provided for clustering.")
        return []

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    # Flatten triplets into string form for embedding
    texts = [f"{t.get('subject','')} {t.get('predicate','')} {t.get('object','')}" for t in triplets]

    # Si aucun modèle passé, on en crée un
    if embedding_model is None:
        print("🧪 Loading default embedding model: BAAI/bge-base-en-v1.5")
        embedding_model = SentenceTransformer("BAAI/bge-base-en-v1.5")

    print(f"🧪 Vectorizing {len(texts)} triplets...")
    embeddings = embedding_model.encode(texts, show_progress_bar=True, convert_to_numpy=True)

    num_samples = embeddings.shape[0]
    actual_num_clusters = min(max_clusters, num_samples)

    if actual_num_clusters < 1:
        print("ℹ️ No samples for clustering after embedding. Returning empty.")
        return []

    if actual_num_clusters == 1 and num_samples > 0:
        print(f"ℹ️ Only 1 cluster will be formed for {num_samples} triplet(s).")
        if output_dir:
            cluster_file_path = os.path.join(output_dir, "cluster_1_input.json")
            with open(cluster_file_path, "w", encoding="utf-8") as f:
                json.dump(triplets, f, indent=2, ensure_ascii=False)
        return [triplets]

    if num_samples < actual_num_clusters:
        print(f"⚠️ Number of samples ({num_samples}) < max_clusters ({max_clusters}). Adjusting to {num_samples}.")
        actual_num_clusters = num_samples

    print(f"🤖 Clustering into {actual_num_clusters} groups using K-Means...")
    try:
        kmeans = KMeans(n_clusters=actual_num_clusters, random_state=42, n_init='auto')
        labels = kmeans.fit_predict(embeddings)
    except Exception as e:
        print(f"🚨 ERROR during K-Means clustering: {e}")
        return [triplets]

    clusters = [[] for _ in range(actual_num_clusters)]
    for i, label in enumerate(labels):
        clusters[label].append(triplets[i])

    if output_dir:
        print(f"💾 Saving clustered triplets to {output_dir}")
        for i, cluster in enumerate(clusters):
            if cluster:
                cluster_file_path = os.path.join(output_dir, f"cluster_{i+1}_input.json")
                with open(cluster_file_path, "w", encoding="utf-8") as f:
                    json.dump(cluster, f, indent=2, ensure_ascii=False)

    return [c for c in clusters if c]