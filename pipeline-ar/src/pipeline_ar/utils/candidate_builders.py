"""
Utilities for building candidate recommendation sets.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd


POPULARITY_EPS = 1e-6
LOT_KEY_SEP = "::"


@dataclass
class CandidateResources:
    co_visitation_neighbors: Dict[str, List[Tuple[str, float]]]
    user_histories: Dict[int, List[str]]
    user_profiles: Dict[int, np.ndarray]
    item_embeddings: Dict[str, np.ndarray]
    category_popularity: Dict[str, float]
    lot_category_lookup: Dict[str, str]


def build_candidate_resources(
    train_structured: pd.DataFrame,
    train_features: pd.DataFrame,
    *,
    max_co_vis_neighbors: int = 100,
) -> Tuple[CandidateResources, Dict[str, float]]:
    train_structured = train_structured.copy()
    train_structured["__lot_key"] = _make_lot_keys(train_structured)

    train_features = train_features.copy()
    train_features["__lot_key"] = _make_lot_keys(train_features)

    interaction_mask = _derive_interaction_mask(train_structured)
    interactions = train_structured[interaction_mask].copy()
    interactions = interactions[interactions["Customer ID"].notna()]

    user_histories = (
        interactions.groupby("Customer ID")["__lot_key"]
        .apply(lambda s: list(dict.fromkeys(s.tolist())))
        .to_dict()
    )

    # category-level prior (works even when new auctions have no lot interactions)
    category_popularity = {}
    if "Category" in interactions.columns:
        cat_counts = interactions.groupby("Category").size().sort_values(ascending=False)
        category_popularity = {str(cat): float(np.log1p(cnt)) for cat, cnt in cat_counts.items()}

    lot_category_lookup = {}
    if "Category" in train_structured.columns:
        lot_category_lookup = (
            train_structured[["__lot_key", "Category"]]
            .dropna(subset=["__lot_key"])
            .drop_duplicates("__lot_key")
            .set_index("__lot_key")["Category"]
            .astype(str)
            .to_dict()
        )
    co_visitation_neighbors = _build_co_visitation_neighbors(
        user_histories,
        max_neighbors=max_co_vis_neighbors,
    )

    item_embeddings = _build_item_embeddings(train_features)
    user_profiles = _build_user_profiles(interactions, item_embeddings)

    metadata = {
        "unique_users": float(len(user_histories)),
        "unique_items": float(len(lot_category_lookup)),
        "average_history_length": float(
            np.mean([len(items) for items in user_histories.values()]) if user_histories else 0.0
        ),
    }

    resources = CandidateResources(
        co_visitation_neighbors=co_visitation_neighbors,
        user_histories=user_histories,
        user_profiles=user_profiles,
        item_embeddings=item_embeddings,
        category_popularity=category_popularity,
        lot_category_lookup=lot_category_lookup,
    )
    return resources, metadata


def generate_candidates_for_split(
    split_structured: pd.DataFrame,
    split_features: pd.DataFrame,
    candidate_resources: CandidateResources,
    *,
    top_k_category: int,
    top_k_covisitation: int,
    top_k_content: int,
    max_candidates: int,
    weights: Dict[str, float],
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    df = split_structured.copy()
    df = df[df["Customer ID"].notna()]
    if df.empty:
        return _empty_candidate_frame(), {"num_candidates": 0.0, "covered_pairs": 0.0, "total_pairs": 0.0}

    df["__lot_key"] = _make_lot_keys(df)
    split_features = split_features.copy()
    split_features["__lot_key"] = _make_lot_keys(split_features)
    split_item_embeddings = _build_item_embeddings(split_features)

    lot_to_item = df.set_index("__lot_key")["Item ID"].astype(str).to_dict()

    auction_items_map: Dict[int, List[str]] = (
        df.groupby("Auction ID")["__lot_key"].apply(lambda s: list(dict.fromkeys(s.tolist()))).to_dict()
    )

    user_auction_pairs = (
        df.groupby(["Customer ID", "Auction ID"])["Item ID"].size().reset_index(name="count")
    )

    co_vis_neighbors = candidate_resources.co_visitation_neighbors
    user_histories = candidate_resources.user_histories
    user_profiles = candidate_resources.user_profiles
    category_popularity = candidate_resources.category_popularity
    lot_category_lookup = candidate_resources.lot_category_lookup

    results: List[Dict] = []
    covered_pairs = 0

    cat_weight = weights.get("category", 1.0)
    covis_weight = weights.get("covisitation", 1.0)
    content_weight = weights.get("content", 1.0)

    user_ids = user_auction_pairs["Customer ID"].to_numpy()
    auction_ids = user_auction_pairs["Auction ID"].to_numpy()
    for user_id_raw, auction_id_raw in zip(user_ids, auction_ids):
        user_id = int(user_id_raw)
        auction_id = int(auction_id_raw)
        auction_items = auction_items_map.get(auction_id, [])
        if not auction_items:
            continue

        candidate_scores: Dict[str, Dict[str, float]] = defaultdict(
            lambda: {"category": 0.0, "covisitation": 0.0, "content": 0.0, "sources": set()}
        )

        _apply_category_candidates(
            auction_items,
            category_popularity,
            lot_category_lookup,
            candidate_scores,
            top_k_category,
        )
        _apply_covisitation_candidates(
            user_id,
            auction_items,
            user_histories,
            co_vis_neighbors,
            candidate_scores,
            top_k_covisitation,
        )
        _apply_content_candidates(
            user_id,
            auction_items,
            user_profiles,
            split_item_embeddings,
            candidate_scores,
            top_k_content,
        )

        # If we still have nothing, fall back to auction-level inventory (top_k_category items)
        if not candidate_scores:
            fallback_rows = _fallback_from_inventory(
                auction_id,
                auction_items,
                category_popularity,
                lot_category_lookup,
                lot_to_item,
                user_id,
                top_k_category,
            )
            if fallback_rows:
                results.append(pd.DataFrame(fallback_rows))
                covered_pairs += 1
            continue

        covered_pairs += 1
        rows = []
        for lot_key, scores in candidate_scores.items():
            combined_score = (
                cat_weight * scores["category"]
                + covis_weight * scores["covisitation"]
                + content_weight * scores["content"]
            )
            if combined_score <= 0.0:
                continue
            item_id = lot_to_item.get(lot_key)
            if item_id is None:
                continue
            rows.append(
                {
                    "Customer ID": user_id,
                    "Auction ID": auction_id,
                    "Item ID": item_id,
                    "category_score": scores["category"],
                    "covisitation_score": scores["covisitation"],
                    "content_score": scores["content"],
                    "combined_score": combined_score,
                    "candidate_sources": "|".join(sorted(scores["sources"])),
                }
            )

        # Pad to max_candidates with remaining auction lots if available
        if len(rows) < max_candidates:
            already = {r["Item ID"] for r in rows}
            remaining_lots = [lot for lot in auction_items if lot_to_item.get(lot) not in already]
            extras: List[Tuple[str, float, str]] = []
            for lot in remaining_lots:
                cat = lot_category_lookup.get(lot)
                score = category_popularity.get(cat, 0.0) if cat is not None else 0.0
                extras.append((lot, score, "category" if score > 0 else "random_fill"))
            extras.sort(key=lambda x: x[1], reverse=True)
            needed = min(max_candidates - len(rows), len(extras))
            for lot_key, score, source in extras[:needed]:
                item_id = lot_to_item.get(lot_key)
                if item_id is None:
                    continue
                rows.append(
                    {
                        "Customer ID": user_id,
                        "Auction ID": auction_id,
                        "Item ID": item_id,
                        "category_score": score if source == "category" else 0.0,
                        "covisitation_score": 0.0,
                        "content_score": 0.0,
                        "combined_score": score if score > 0 else POPULARITY_EPS,
                        "candidate_sources": source,
                    }
                )

        if not rows:
            continue

        candidate_frame = pd.DataFrame(rows)
        candidate_frame = candidate_frame.sort_values(
            "combined_score", ascending=False
        ).head(max_candidates)
        results.append(candidate_frame)

    if not results:
        return _empty_candidate_frame(), {
            "num_candidates": 0.0,
            "covered_pairs": float(covered_pairs),
            "total_pairs": float(len(user_auction_pairs)),
        }

    candidates = pd.concat(results, ignore_index=True)
    metadata = {
        "num_candidates": float(len(candidates)),
        "covered_pairs": float(covered_pairs),
        "total_pairs": float(len(user_auction_pairs)),
        "average_candidates_per_pair": float(
            len(candidates) / covered_pairs if covered_pairs else 0.0
        ),
    }
    return candidates, metadata


# ---------------------------------------------------------------------------
# Internal helper functions
# ---------------------------------------------------------------------------


def _build_co_visitation_neighbors(
    user_histories: Dict[int, List[str]],
    *,
    max_neighbors: int,
) -> Dict[str, List[Tuple[str, float]]]:
    co_vis_counts: Dict[str, Counter] = defaultdict(Counter)

    for items in user_histories.values():
        unique_items = list(dict.fromkeys(items))
        for i, item_i in enumerate(unique_items):
            for item_j in unique_items[i + 1 :]:
                co_vis_counts[item_i][item_j] += 1
                co_vis_counts[item_j][item_i] += 1

    neighbors: Dict[str, List[Tuple[str, float]]] = {}
    for item_id, counter in co_vis_counts.items():
        if not counter:
            continue
        top_neighbors = counter.most_common(max_neighbors)
        neighbors[item_id] = [
            (neighbor, float(count)) for neighbor, count in top_neighbors
        ]
    return neighbors


def _build_item_embeddings(features: pd.DataFrame) -> Dict[str, np.ndarray]:
    embedding_cols = [col for col in features.columns if col.startswith("text_emb_")]
    if not embedding_cols:
        return {}

    required_cols = {"Auction ID", "Item ID"}
    missing = required_cols - set(features.columns)
    if missing:
        raise ValueError(f"Item embedding features missing columns: {sorted(missing)}")

    emb_frame = features[embedding_cols + ["__lot_key"]].copy()
    emb_frame[embedding_cols] = emb_frame[embedding_cols].replace([np.inf, -np.inf], np.nan)
    emb_frame[embedding_cols] = emb_frame[embedding_cols].fillna(0.0)

    embeddings = (
        emb_frame
        .groupby("__lot_key")[embedding_cols]
        .mean()
    )
    vectors = embeddings.to_numpy(dtype=np.float64)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    normalized_vectors = np.nan_to_num(vectors / norms, nan=0.0, posinf=0.0, neginf=0.0)

    return {
        lot_key: normalized_vectors[idx]
        for idx, lot_key in enumerate(embeddings.index.astype(str))
    }


def _build_user_profiles(
    interactions: pd.DataFrame,
    item_embeddings: Dict[str, np.ndarray],
) -> Dict[int, np.ndarray]:
    if not item_embeddings or interactions.empty:
        return {}

    profiles: Dict[int, np.ndarray] = {}

    for user_id, group in interactions.groupby("Customer ID"):
        vectors: List[np.ndarray] = []
        for lot_key in group["__lot_key"].astype(str):
            vec = item_embeddings.get(lot_key)
            if vec is not None:
                vectors.append(vec)
        if not vectors:
            continue
        profile = np.mean(vectors, axis=0)
        norm = np.linalg.norm(profile)
        if norm > 0.0:
            profile = profile / norm
        profile = np.nan_to_num(profile, nan=0.0, posinf=0.0, neginf=0.0)
        profiles[int(user_id)] = profile
    return profiles


def _apply_category_candidates(
    auction_items: Iterable[str],
    category_popularity: Dict[str, float] | None,
    lot_category_lookup: Dict[str, str] | None,
    candidate_scores: Dict[str, Dict[str, float]],
    top_k: int,
) -> None:
    if not category_popularity or not lot_category_lookup:
        return
    ranked_items: List[Tuple[str, float]] = []
    for lot_key in auction_items:
        cat = lot_category_lookup.get(lot_key)
        if cat is None:
            continue
        score = category_popularity.get(cat, 0.0)
        if score > 0.0:
            ranked_items.append((lot_key, score))
    ranked_items.sort(key=lambda x: x[1], reverse=True)
    for lot_key, score in ranked_items[:top_k]:
        adjusted_score = POPULARITY_EPS if score <= 0.0 else score
        entry = candidate_scores[lot_key]
        entry["category"] = float(adjusted_score)
        entry["sources"].add("category")


def _apply_covisitation_candidates(
    user_id: int,
    auction_items: Iterable[str],
    user_histories: Dict[int, List[str]],
    co_vis_neighbors: Dict[str, List[Tuple[str, float]]],
    candidate_scores: Dict[str, Dict[str, float]],
    top_k: int,
) -> None:
    history_items = user_histories.get(user_id)
    if not history_items:
        return

    history_set = set(history_items)
    scores: Counter = Counter()
    auction_item_set = set(map(str, auction_items))

    for hist_item in history_items:
        neighbors = co_vis_neighbors.get(hist_item)
        if not neighbors:
            continue
        for neighbor_item, neighbor_score in neighbors:
            if neighbor_item in auction_item_set and neighbor_item not in history_set:
                scores[neighbor_item] += neighbor_score

    if not scores:
        return

    for lot_key, score in scores.most_common(top_k):
        entry = candidate_scores[lot_key]
        entry["covisitation"] = float(np.log1p(score))
        entry["sources"].add("covisitation")


def _apply_content_candidates(
    user_id: int,
    auction_items: Iterable[str],
    user_profiles: Dict[int, np.ndarray],
    candidate_item_embeddings: Dict[str, np.ndarray],
    candidate_scores: Dict[str, Dict[str, float]],
    top_k: int,
) -> None:
    profile = user_profiles.get(user_id)
    if profile is None or not candidate_item_embeddings:
        return

    auction_item_list = list(map(str, auction_items))
    vectors: List[np.ndarray] = []
    valid_items: List[str] = []

    for item_id in auction_item_list:
        vec = candidate_item_embeddings.get(item_id)
        if vec is not None:
            vectors.append(vec)
            valid_items.append(item_id)

    if not vectors:
        return

    matrix = np.vstack(vectors)
    matrix = np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)
    profile = np.nan_to_num(profile, nan=0.0, posinf=0.0, neginf=0.0)
    if not np.any(profile):
        return

    sims = matrix @ profile
    sims = np.nan_to_num(sims, nan=0.0, posinf=0.0, neginf=0.0)
    top_indices = np.argsort(-sims)[:top_k]

    for idx in top_indices:
        item_id = valid_items[int(idx)]
        score = float(max(sims[int(idx)], 0.0))
        if score <= 0.0:
            continue
        entry = candidate_scores[item_id]
        entry["content"] = score
        entry["sources"].add("content")


def _empty_candidate_frame() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "Customer ID",
            "Auction ID",
            "Item ID",
            "category_score",
            "covisitation_score",
            "content_score",
            "combined_score",
            "candidate_sources",
        ]
    )


def _fallback_from_inventory(
    auction_id: int,
    auction_items: Iterable[str],
    category_popularity: Dict[str, float],
    lot_category_lookup: Dict[str, str],
    lot_to_item: Dict[str, str],
    user_id: int,
    top_k: int,
) -> List[Dict]:
    """
    Use auction inventory to build minimal candidates when other signals are absent.
    Fills up to top_k (or auction size) using category priors first, then random lots.
    """
    # Ensure deterministic ordering of auction items
    auction_items_list = list(dict.fromkeys(map(str, auction_items)))
    if not auction_items_list:
        return []

    chosen: List[Tuple[str, float, str]] = []

    # Category-prior ranked lots
    if category_popularity and lot_category_lookup:
        cat_rows: List[Tuple[str, float]] = []
        for lot in auction_items_list:
            cat = lot_category_lookup.get(lot)
            if cat is None:
                continue
            score = category_popularity.get(cat, 0.0)
            if score > 0.0:
                cat_rows.append((lot, score))
        cat_rows.sort(key=lambda x: x[1], reverse=True)
        cap = min(top_k, len(cat_rows))
        chosen.extend([(lot, score, "category") for lot, score in cat_rows[:cap]])

    # Random fill to reach ceiling
    if len(chosen) < min(top_k, len(auction_items_list)):
        needed = min(top_k, len(auction_items_list)) - len(chosen)
        already = {lot for lot, _, _ in chosen}
        remaining = [lot for lot in auction_items_list if lot not in already]
        if remaining and needed > 0:
            rng = np.random.default_rng()
            sampled = rng.choice(remaining, size=min(needed, len(remaining)), replace=False)
            for lot in sampled:
                chosen.append((lot, POPULARITY_EPS, "random_fill"))

    rows: List[Dict] = []
    for lot_key, score, source in chosen:
        item_id = lot_to_item.get(lot_key)
        if item_id is None:
            continue
        rows.append(
            {
                "Customer ID": user_id,
                "Auction ID": auction_id,
                "Item ID": item_id,
                "category_score": score if source == "category" else 0.0,
                "covisitation_score": 0.0,
                "content_score": 0.0,
                "combined_score": score,
                "candidate_sources": source,
            }
        )
    return rows


def _derive_interaction_mask(df: pd.DataFrame) -> pd.Series:
    if "Interaction" in df.columns:
        return df["Interaction"].fillna(False).astype(bool)

    signal_cols = [col for col in ("Sold", "Inquiry", "PreBid") if col in df.columns]
    if not signal_cols:
        raise ValueError(
            "Candidate generation requires at least one of: Interaction, Sold, Inquiry, PreBid."
        )

    mask = pd.Series(False, index=df.index)
    for col in signal_cols:
        mask = mask | df[col].fillna(False).astype(bool)
    return mask


def _make_lot_keys(df: pd.DataFrame) -> pd.Series:
    auction = df["Auction ID"].astype(str)
    item = df["Item ID"].astype(str)
    return auction + LOT_KEY_SEP + item
