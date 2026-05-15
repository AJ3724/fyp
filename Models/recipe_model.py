# ── recipe_model.py ──────────────────────────────────────────────────────────
# Auto-generated from notebook. scikit-learn version: 1.6.1
# Usage: from recipe_model import recommend
# -----------------------------------------------------------------------------

import json
import joblib
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

# ── PATHS (update if needed) ──────────────────────────────────────────────────
MODELS_DIR = 'Models'

# ── LOAD ARTIFACTS ────────────────────────────────────────────────────────────
with open(f'{MODELS_DIR}/recipes.json') as f:
    _recipes_data = json.load(f)

_vectorizer      = joblib.load(f'{MODELS_DIR}/recipe_vectorizer.pkl')
_recipe_matrix   = joblib.load(f'{MODELS_DIR}/recipe_matrix.pkl')
_URGENCY_WEIGHTS = joblib.load(f'{MODELS_DIR}/urgency_weights.pkl')

print(f'[recipe_model] Loaded {len(_recipes_data)} recipes ✅')


# ── INTERNAL HELPERS ──────────────────────────────────────────────────────────
def _compute_urgency_score(matched_ingredients, fridge_items):
    item_map = {item['name'].lower(): item['status'] for item in fridge_items}
    score = 0.0
    for ing in matched_ingredients:
        status = item_map.get(ing, 'good')
        score += _URGENCY_WEIGHTS.get(status, 1.0)
    return score


# ── PUBLIC API ────────────────────────────────────────────────────────────────
def recommend(fridge_items: list, top_n: int = 5) -> list:
    """
    Recommend recipes based on fridge contents.

    Args:
        fridge_items: list of dicts with keys:
                      'name'           (str)   - ingredient name
                      'status'         (str)   - 'good' | 'acceptable' | 'danger' | 'spoiled'
                      'life_remaining' (float) - days remaining
        top_n: number of recommendations to return

    Returns:
        list of dicts with recipe details and scores, sorted by final_score desc
    """
    fridge_str = ' '.join(
        item['name'].lower().replace(' ', '_')
        for item in fridge_items
        if item['status'] != 'spoiled'
    )

    if not fridge_str.strip():
        return []

    fridge_vec    = _vectorizer.transform([fridge_str])
    cosine_scores = cosine_similarity(fridge_vec, _recipe_matrix).flatten()
    available     = {item['name'].lower() for item in fridge_items if item['status'] != 'spoiled'}

    results = []
    for idx, recipe in enumerate(_recipes_data):
        if cosine_scores[idx] == 0:
            continue
        matched = [i for i in recipe['ingredient_list'] if i in available]
        urgency = _compute_urgency_score(matched, fridge_items) if matched else 1.0
        final   = float(cosine_scores[idx]) * urgency
        results.append({
            'recipe_id'          : recipe['recipe_id'],
            'dish_name'          : recipe['dish_name'],
            'category'           : recipe['category'],
            'matched_ingredients': matched,
            'cosine_score'       : round(float(cosine_scores[idx]), 4),
            'urgency_score'      : round(urgency, 4),
            'final_score'        : round(final, 4)
        })

    results.sort(key=lambda x: x['final_score'], reverse=True)
    return results[:top_n]