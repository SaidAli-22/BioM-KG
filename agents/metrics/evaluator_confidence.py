import json
import os

# Chemin vers ton fichier final_verified_triplets.json
input_file = "C:/MAVer-KG/outputs/commonsense_verifier/final_verified_triplets.json"

def load_triplets(file_path):
    """Charge les triplets depuis un fichier JSON."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Fichier non trouvé : {file_path}")
    
    with open(file_path, "r", encoding="utf-8") as f:
        triplets = json.load(f)
    return triplets

def calculate_average_confidence(triplets):
    """Calcule la moyenne de la confidence des triplets."""
    if not triplets:
        return 0.0
    
    total_score = 0.0
    for t in triplets:
        # On prend le score calculé par Commonsense Verifier
        total_score += t.get("score", 0.0)
    
    average_confidence = total_score / len(triplets)
    return average_confidence

def main():
    triplets = load_triplets(input_file)
    avg_confidence = calculate_average_confidence(triplets)
    
    print(f"Nombre de triplets validés : {len(triplets)}")
    print(f"Confidence moyenne : {avg_confidence:.4f}")

if __name__ == "__main__":
    main()