import yaml
import json
import os
import requests
import time

# URL du Biolink Model
BIOLINK_URL = "https://raw.githubusercontent.com/biolink/biolink-model/master/biolink-model.yaml"

# Chemin du fichier JSON
OUTPUT_FILE = "C:/MAVer-KG/biolink_predicates_canonical.json"

# Intervalle de mise à jour (jours)
UPDATE_INTERVAL_DAYS = 7


def download_biolink_model():
    print("📥 Téléchargement du Biolink Model...")
    response = requests.get(BIOLINK_URL)
    response.raise_for_status()
    return yaml.safe_load(response.text)


def extract_predicates(data):
    slots = data["slots"]
    predicates = []

    # === TA FONCTION ===
    def is_predicate(slot_name):
        slot = slots.get(slot_name, {})
        
        if slot_name == "related to":
            return True

        parent = slot.get("is_a")
        if parent:
            if parent == "related to":
                return True
            return is_predicate(parent)
        
        if "mixins" in slot and "related to" in slot["mixins"]:
            return True
        
        return False
    # ====================

    for name, item in slots.items():
        if is_predicate(name):
            # Enlever les inverses
            if "inverse" not in item:
                predicates.append(name)

    return sorted(set(predicates))


def save_predicates(predicates):
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(predicates, f, indent=2, ensure_ascii=False)
    print(f"💾 Fichier sauvegardé : {OUTPUT_FILE}")
    print(f"📊 Nombre de prédicats : {len(predicates)}")


def file_is_old(filepath, days):
    if not os.path.exists(filepath):
        return True
    file_age = time.time() - os.path.getmtime(filepath)
    return file_age > days * 24 * 3600


def update_biolink():
    data = download_biolink_model()
    predicates = extract_predicates(data)
    save_predicates(predicates)


def main():
    # Si fichier n'existe pas → création
    if not os.path.exists(OUTPUT_FILE):
        print("📁 Fichier non trouvé → Création...")
        update_biolink()

    # Si fichier existe mais ancien → mise à jour
    elif file_is_old(OUTPUT_FILE, UPDATE_INTERVAL_DAYS):
        print("🔄 Fichier ancien → Mise à jour...")
        update_biolink()

    # Sinon → rien
    else:
        print("✅ Fichier déjà à jour.")


if __name__ == "__main__":
    main()