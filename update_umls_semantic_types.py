import requests
import zipfile
import io
import os
import json
from tqdm import tqdm
import time

# ----- CONFIG -----
API_KEY = "42a934d4-94b2-40b3-bedd-db73ee7089f4"
OUTPUT_DIR = "C:/MAVer-KG"
LOCAL_ZIP = os.path.join(OUTPUT_DIR, "umls-full-release.zip")
JSON_PATH = os.path.join(OUTPUT_DIR, "sty_labels_list.json")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ----- 1️⃣ Obtenir la dernière Full Release -----
release_api = "https://uts-ws.nlm.nih.gov/releases"
params = {"releaseType": "umls-full-release", "current": "true"}
response = requests.get(release_api, params=params)
data = response.json()
full_release_url = data[0]['downloadUrl']
print("URL Full Release :", full_release_url)

# ----- 2️⃣ Télécharger le zip avec progress bar et retries -----
def download_file(url, params, local_file, max_retries=5):
    for attempt in range(max_retries):
        try:
            with requests.get(url, params=params, stream=True, timeout=60) as r:
                r.raise_for_status()
                total = int(r.headers.get('content-length', 0))
                with open(local_file, 'wb') as f, tqdm(total=total, unit='B', unit_scale=True, desc="Téléchargement") as pbar:
                    for chunk in r.iter_content(chunk_size=1024*1024):
                        if chunk:
                            f.write(chunk)
                            pbar.update(len(chunk))
            print("Téléchargement terminé !")
            return
        except (requests.exceptions.ChunkedEncodingError, requests.exceptions.ConnectionError) as e:
            print(f"Erreur {e}, tentative {attempt+1}/{max_retries}")
            time.sleep(5)
    raise Exception("Impossible de télécharger après plusieurs tentatives")

download_file(
    "https://uts-ws.nlm.nih.gov/download",
    params={"url": full_release_url, "apiKey": API_KEY},
    local_file=LOCAL_ZIP
)

# ----- 3️⃣ Extraire SRDEF.RRF et récupérer les types sémantiques -----
def extract_all_sty_labels(zip_path, json_path):
    with zipfile.ZipFile(zip_path, 'r') as main_zip:
        # Chercher mmsys.zip
        mmsys_path = None
        for name in main_zip.namelist():
            if name.endswith("mmsys.zip"):
                mmsys_path = name
                print("mmsys trouvé :", name)
                break
        if not mmsys_path:
            raise Exception("mmsys.zip non trouvé dans le zip principal")

        # Lire mmsys.zip en mémoire
        mmsys_data = main_zip.read(mmsys_path)
        with zipfile.ZipFile(io.BytesIO(mmsys_data)) as mmsys_zip:

            # Chercher SRDEF
            srdef_file = None
            for file in mmsys_zip.namelist():
                if "config/2025AB/SRDEF" in file:
                    srdef_file = file
                    break
            if not srdef_file:
                raise Exception("SRDEF non trouvé dans mmsys.zip")
            print("SRDEF trouvé :", srdef_file)

            # Lire le contenu de SRDEF
            srdef_data = mmsys_zip.read(srdef_file)
            srdef_text = srdef_data.decode("utf-8")

            # Extraire tous les STY (juste colonne 3 = nom)
            sty_labels = []
            for line in srdef_text.splitlines():
                if line.startswith("STY|"):
                    parts = line.strip().split("|")
                    if len(parts) > 2:
                        name = parts[2].strip()
                        if name and name not in sty_labels:
                            sty_labels.append(name)

            # Sauvegarder ou mettre à jour JSON
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(sty_labels, f, indent=4, ensure_ascii=False)

            print(f"Fichier '{json_path}' créé / mis à jour avec {len(sty_labels)} types sémantiques.")

extract_all_sty_labels(LOCAL_ZIP, JSON_PATH)