import spacy
import pandas as pd
import re
import json
from difflib import SequenceMatcher

# ==============================
# 🔹 1. Charger spaCy
# ==============================
nlp = spacy.load("en_core_sci_sm")

# ==============================
# 🔹 2. Charger MRCONSO
# ==============================
print("Chargement MRCONSO...")

mrconso = pd.read_csv(
    "C:/MAVer-KG/MRCONSO.RRF",
    sep="|",
    header=None,
    usecols=[1, 12, 14],
    names=["LAT", "TTY", "TERM"],
    dtype=str
)

mrconso_filtered = mrconso[
    (mrconso["LAT"] == "ENG") &
    (mrconso["TTY"].isin(["PN", "PT", "MH"]))
]

# ==============================
# 🔹 3. Normalisation
# ==============================
def normalize(text):
    text = text.lower()
    text = re.sub(r"\(.*?\)", "", text)
    text = text.replace("-", " ")
    text = re.sub(r"[^\w\s]", "", text)

    stopwords = {"factor", "protein", "gene", "transcription"}
    words = [w for w in text.split() if w not in stopwords]

    return " ".join(words).strip()


# ==============================
# 🔹 4. UMLS SET
# ==============================
umls_set = set(
    normalize(term)
    for term in mrconso_filtered["TERM"]
    if isinstance(term, str)
)

print("UMLS terms loaded:", len(umls_set))


# ==============================
# 🔹 5. Matching
# ==============================
def similarity(a, b):
    return SequenceMatcher(None, a, b).ratio()


def match_entity(ent_norm, umls_set):

    if ent_norm in umls_set:
        return True

    words = ent_norm.split()
    for i in range(len(words)):
        for j in range(i + 1, len(words) + 1):
            sub = " ".join(words[i:j])
            if sub in umls_set:
                return True

    for term in umls_set:
        if similarity(ent_norm, term) > 0.90:
            return True

    return False


# ==============================
# 🔹 6. LOAD TEXT FROM FILE
# ==============================
def load_text(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


text = load_text("sentences.txt")  # ou ton fichier .txt


doc = nlp(text)

with doc.retokenize() as retokenizer:
    spans = list(doc.ents)
    for span in spans:
        retokenizer.merge(span)


# ==============================
# 🔹 7. Matching + extraction
# ==============================
filtered_entities = []

print("\n=== DEBUG ===\n")

for ent in doc.ents:
    print("NER:", ent.text)

print("\n=== MATCHING ===\n")

for ent in doc.ents:
    ent_norm = normalize(ent.text)

    if match_entity(ent_norm, umls_set):
        filtered_entities.append(ent.text)
        print("KEEP :", ent.text)
    else:
        print("DROP :", ent.text)


# ==============================
# 🔹 8. SUPPRESSION DES DOUBLONS (IMPORTANT)
# ==============================
filtered_entities = list(set(filtered_entities))


# ==============================
# 🔹 9. EXPORT JSON
# ==============================
output = {
    "entities": filtered_entities
}

with open("C:/MAVer-KG/biomedical_entities.json", "w", encoding="utf-8") as f:
    json.dump(output, f, indent=4, ensure_ascii=False)


# ==============================
# 🔹 10. AFFICHAGE FINAL
# ==============================
print("\n=== ENTITÉS FINALES ===\n")

for ent in filtered_entities:
    print(ent, "ENTITY")

print("\nJSON sauvegarder : biomedical_entities.json")