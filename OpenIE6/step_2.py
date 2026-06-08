import json
import re
from difflib import SequenceMatcher

# ==============================
# 🔹 1. Charger UMLS entities
# ==============================
with open("C:/MAVer-KG/biomedical_entities.json", "r", encoding="utf-8") as f:
    data = json.load(f)

umls_set = set(e.lower().strip() for e in data["entities"])


# ==============================
# 🔹 2. Charger acronymes UMLS (LRABR)
# ==============================
def normalize_acronym(text):
    return re.sub(r"[^a-z0-9]", "", text.lower())


acronym_dict = {}

with open("C:/MAVer-KG/LRABR", "r", encoding="utf-8") as f:
    for line in f:
        parts = line.strip().split("|")
        if len(parts) >= 5:
            short = normalize_acronym(parts[1])
            long_form = parts[4].lower().strip()

            if short and long_form:
                acronym_dict[short] = long_form

print("Acronymes chargés:", len(acronym_dict))


# ==============================
# 🔹 3. Nettoyage texte
# ==============================
def clean(text):
    text = text.lower().strip()
    text = re.sub(r"\(.*?\)", "", text)
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def norm(text):
    return re.sub(r"\s+", " ", text.lower().strip())


# ==============================
# 🔹 4. nettoyage relation
# ==============================
def clean_relation(rel):
    rel = rel.lower()
    rel = re.sub(r"[^a-z\s]", "", rel)
    rel = re.sub(r"\s+", " ", rel).strip()
    return " ".join(rel.split()[:6])  # pas trop long


# ==============================
# 🔹 5. filtres sujets parasites
# ==============================
STOP_START = {"a", "by", "with", "from", "the", "of", "in", "on", "to"}

def clean_subject(s):
    words = s.split()

    # enlever seulement début parasite
    while words and words[0] in STOP_START:
        words.pop(0)

    return " ".join(words).strip()


# ==============================
# 🔹 6. résolution entités + acronymes
# ==============================
def resolve_entity(ent):

    ent = ent.lower().strip()

    # exact UMLS
    if ent in umls_set:
        return ent

    # acronyme (TD2M → type 2 diabetes)
    ent_norm = normalize_acronym(ent)

    if ent_norm in acronym_dict:
        return acronym_dict[ent_norm]

    return ent


# ==============================
# 🔹 7. parsing OpenIE
# ==============================
triplets = []

with open("predictions.txt.allennlp", "r", encoding="utf-8") as f:
    for line in f:

        match = re.search(
            r"<arg1>\s*(.*?)\s*</arg1>\s*<rel>\s*(.*?)\s*</rel>\s*<arg2>\s*(.*?)\s*</arg2>",
            line
        )

        if match:
            s = clean(match.group(1))
            r = clean(match.group(2))
            o = clean(match.group(3))

            triplets.append((s, r, o))


# ==============================
# 🔹 8. mapping UMLS + acronymes
# ==============================
mapped = []

print("\n=== MAPPING ===\n")

for s, r, o in triplets:

    s = clean_subject(s)
    o = clean_subject(o)

    s = resolve_entity(s)
    o = resolve_entity(o)

    # skip vide
    if not s or not o:
        continue

    # au moins UNE entité UMLS
    if (s in umls_set) or (o in umls_set):

        r = clean_relation(r)

        if r in ["", "is", "are", "was", "were"]:
            continue

        mapped.append({
            "subject": s,
            "relation": r,
            "object": o
        })


# ==============================
# 🔹 9. DÉDOUBLONNAGE INTELLIGENT
# ==============================
def sim(a, b):
    return SequenceMatcher(None, a, b).ratio()

final_kg = []

for t in mapped:

    duplicate = False

    for e in final_kg:
        if (
            sim(t["subject"], e["subject"]) > 0.9 and
            sim(t["relation"], e["relation"]) > 0.85 and
            sim(t["object"], e["object"]) > 0.9
        ):
            duplicate = True
            break

    if not duplicate:
        final_kg.append(t)


# ==============================
# 🔹 10. EXPORT
# ==============================
with open("C:/MAVer-KG/kg_final_clean.json", "w", encoding="utf-8") as f:
    json.dump(final_kg, f, indent=4, ensure_ascii=False)


# ==============================
# 🔹 11. STATS
# ==============================
print("\n=== FINAL KG ===")
print("Triplets brut:", len(triplets))
print("Après mapping:", len(mapped))
print("Final:", len(final_kg))
print("Export: kg_final_clean.json")