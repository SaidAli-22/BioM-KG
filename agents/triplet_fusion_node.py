import json
import os
from difflib import SequenceMatcher


# =========================
# SIMILARITY FUNCTION
# =========================
def similarity(a, b):
    return SequenceMatcher(None, a.lower().strip(), b.lower().strip()).ratio()


def is_duplicate(t1, t2, threshold=0.9):
    return (
        similarity(t1.get("subject", ""), t2.get("subject", "")) > threshold and
        similarity(t1.get("predicate", ""), t2.get("predicate", "")) > threshold and
        similarity(t1.get("object", ""), t2.get("object", "")) > threshold
    )


# =========================
# NODE
# =========================
def triplet_fusion_node(config):

    def invoke(state):

        print("🚀 FUSION LLM + OpenIE6 (with similarity)")

        # =========================
        # PATHS
        # =========================
        llm_path = r"C:\MAVer-KG\outputs\triplet_extractor\all_inferred_relations.json"
        openie_path = r"C:\MAVer-KG\kg_final_clean.json"

        # =========================
        # LOAD FILES
        # =========================
        llm_triplets = []
        openie_triplets = []

        if os.path.exists(llm_path):
            with open(llm_path, "r", encoding="utf-8") as f:
                llm_triplets = json.load(f)

        if os.path.exists(openie_path):
            with open(openie_path, "r", encoding="utf-8") as f:
                openie_triplets = json.load(f)

        # =========================
        # CONVERT OPENIE6 FORMAT
        # =========================
        def convert_openie(t):
            return {
                "subject": t.get("subject", ""),
                "predicate": t.get("relation", ""),  # mapping important
                "object": t.get("object", "")
            }

        openie_triplets = [convert_openie(t) for t in openie_triplets]

        # =========================
        # FUSION
        # =========================
        all_triplets = llm_triplets + openie_triplets

        # =========================
        # DEDUP WITH SEMANTIC SIMILARITY
        # =========================
        final = []

        for t in all_triplets:
            duplicate = False

            for kept in final:
                if is_duplicate(t, kept, threshold=0.9):
                    duplicate = True
                    break

            if not duplicate:
                final.append(t)

        # =========================
        # LOGGING
        # =========================
        print(f"LLM Triplets      : {len(llm_triplets)}")
        print(f"OpenIE6 Triplets  : {len(openie_triplets)}")
        print(f"Fused Triplets    : {len(all_triplets)}")
        print(f"Final (clean)     : {len(final)}")

        # =========================
        # SAVE OUTPUT
        # =========================
        output_path = r"C:\MAVer-KG\outputs\fusion\merged_triplets.json"
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(final, f, indent=2, ensure_ascii=False)

        print(f"📁 Saved: {output_path}")

        # =========================
        # RETURN TO PIPELINE
        # =========================
        return {
            "inferred_relations": final
        }

    return invoke