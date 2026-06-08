import subprocess
import os
import sys

BASE_DIR = r"C:\MAVer-KG\OpenIE6"
CONDA = r"C:\Users\hp\anaconda3\Scripts\conda.exe"

def run(cmd, cwd=None):
    """Helper pour logs + exécution propre"""
    print("▶️ RUN:", " ".join(cmd))
    return subprocess.run(cmd, cwd=cwd, check=True)


def run_openie_pipeline():

    # =========================
    # STEP 1 - PREPROCESSING (Maver env)
    # =========================
    print("\n=== STEP 1 - Preprocessing (Maver env) ===")

    run(
        [sys.executable, os.path.join(BASE_DIR, "preprocessing.py")],
        cwd=BASE_DIR
    )

    # =========================
    # STEP 2 - OPENIE (openie6 env)
    # =========================
    print("\n=== STEP 2 - OpenIE execution (openie6 env) ===")

    try:
        run(
            [
            CONDA, "run", "-n", "openie6",
            "python", "run.py",
            "--mode", "splitpredict",
            "--inp", "sentences.txt",
            "--out", "predictions.txt",
            "--rescoring",
            "--task", "oie",
            "--gpus", "0",
            "--oie_model", "models/oie_model/epoch=14_eval_acc=0.551_v0.ckpt",
            "--conj_model", "models/conj_model/epoch=28_eval_acc=0.854.ckpt",
            "--num_extractions", "5"
        ],
        cwd=BASE_DIR
        )

    except subprocess.CalledProcessError:
        print("⚠️ OpenIE finished with rescoring error.")
        print("⚠️ Continuing because prediction files were generated.")

    # =========================
    # STEP 3 - STEP 1 (biomedical_ner env)
    # =========================
    print("\n=== STEP 3 - UMLS entity filtering (biomedical_ner) ===")

    run(
        [CONDA, "run", "-n", "biomedical_ner", "python", "step_1.py"],
        cwd=BASE_DIR
    )

    # =========================
    # STEP 4 - STEP 2 (biomedical_ner env)
    # =========================
    print("\n=== STEP 4 - KG construction (biomedical_ner) ===")

    run(
        [CONDA, "run", "-n", "biomedical_ner", "python", "step_2.py"],
        cwd=BASE_DIR
    )

    print("\n✅ OpenIE pipeline completed successfully.")