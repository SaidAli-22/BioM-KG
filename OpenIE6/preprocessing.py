import fitz
import re


# =========================
# 1. EXTRACTION PDF
# =========================
def pdf_to_text(pdf_path):
    doc = fitz.open(pdf_path)
    text = ""

    for page in doc:
        text += page.get_text("text") + "\n"

    return text


# =========================
# 2. CLEAN TEXT (ROBUST)
# =========================
def clean_text(text):

    lines = text.split("\n")
    clean_lines = []

    for line in lines:
        line = line.strip()

        if len(line) < 15:
            continue

        # ❌ emails / URLs
        if "@" in line or "http" in line or "www" in line:
            continue

        # ❌ sections inutiles
        if any(x in line.lower() for x in [
            "conflict", "funding", "author", "corresponding",
            "available from", "journal", "issn"
        ]):
            continue

        # ❌ lignes dominées par chiffres
        if len(re.findall(r"\d", line)) > len(line) * 0.3:
            continue

        # ❌ citations numérotées
        if re.match(r"^\d+[\.\)]", line):
            continue

        # ❌ lignes ALL CAPS (titres)
        if line.isupper():
            continue

        # ❌ lignes type auteurs (Ahmed A., etc.)
        if re.match(r"^[A-Z][a-z]+\s[A-Z]\.", line):
            continue

        clean_lines.append(line)

    text = " ".join(clean_lines)

    # réparer mots coupés
    text = re.sub(r"-\s+", "", text)

    # supprimer références (3,4) ou (10-12)
    text = re.sub(r"\(\s*\d+[\d,\-\s]*\)", " ", text)

    # supprimer caractères non ASCII
    text = re.sub(r"[^\x00-\x7F]+", " ", text)

    # nettoyer espaces
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# =========================
# 3. SPLIT INTELLIGENT
# =========================
def split_sentences(text):

    sentences = re.split(r'(?<=[.!?])\s+', text)
    clean_sentences = []

    for s in sentences:
        s = s.strip()

        # ❌ taille
        if len(s) < 40 :
            continue

        # ❌ trop de ponctuation = bruit
        if len(re.findall(r"[^\w\s]", s)) > len(s) * 0.25:
            continue

        # ❌ pas de lettres
        if not re.search(r"[a-zA-Z]", s):
            continue

        # ❌ références cachées
        if re.search(r"\b\d{4}\b", s) and len(s.split()) < 12:
            continue

        # ❌ phrases cassées
        if any(x in s for x in ["...", "??", " et al", "Fig", "Table"]):
            continue

        # ❌ trop de virgules (liste)
        if s.count(",") > 4:
            continue


        # ❌ débuts suspects (titres)
        if re.match(r"^[A-Z][a-z]+\s[A-Z][a-z]+,", s):
            continue

        clean_sentences.append(s)

    return clean_sentences


# =========================
# 4. POST-CLEAN SENTENCES
# =========================
def refine_sentences(sentences):

    refined = []

    for s in sentences:

        # enlever espaces inutiles
        s = re.sub(r"\s+", " ", s)

        # corriger erreurs courantes
        s = s.replace(" ,", ",")
        s = s.replace(" .", ".")

        # enlever début bizarre (reste de titre)
        s = re.sub(r"^[^a-zA-Z]+", "", s)

        refined.append(s.strip())

    return refined


# =========================
# 5. FORMAT OPENIE6
# =========================
def format_for_openie(sentences):

    formatted = []

    for s in sentences:
        if not s.endswith("."):
            s += "."
        formatted.append(s)

    return formatted


# =========================
# 6. SAVE
# =========================
def save_sentences(sentences, output_path):
    with open(output_path, "w", encoding="utf-8") as f:
        for s in sentences:
            f.write(s + "\n")


# =========================
# 7. PIPELINE COMPLET
# =========================
def pdf_to_openie_input(pdf_path, output_txt):

    print("📄 Loading PDF...")
    raw_text = pdf_to_text(pdf_path)

    print("🧹 Cleaning text...")
    clean = clean_text(raw_text)

    print("✂️ Splitting sentences...")
    sentences = split_sentences(clean)

    print("🔧 Refining sentences...")
    sentences = refine_sentences(sentences)

    print("🧾 Formatting...")
    sentences = format_for_openie(sentences)

    print(f"✅ Clean sentences: {len(sentences)}")

    save_sentences(sentences, output_txt)

    print("🚀 DONE - Ready for OpenIE6")


# =========================
# RUN
# =========================
if __name__ == "__main__":
    pdf_to_openie_input("C:/MAVer-KG/files/biomedical.pdf", "C:/MAVer-KG/OpenIE6/sentences.txt")