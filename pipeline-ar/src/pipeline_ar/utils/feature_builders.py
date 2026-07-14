"""
Helpers for leakage-safe feature engineering.
"""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

try:
    import geonamescache
except ImportError:  # pragma: no cover - optional dependency
    geonamescache = None

try:
    import pycountry
except ImportError:  # pragma: no cover - optional dependency
    pycountry = None

import numpy as np
import pandas as pd
import yaml
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline as SklearnPipeline


@dataclass
class StructuredFeatureResult:
    train_features: pd.DataFrame
    val_features: pd.DataFrame
    user_feature_columns: List[str]
    item_feature_columns: List[str]
    global_feature_columns: List[str]


@dataclass
class TextEmbeddingResult:
    train_features: pd.DataFrame
    val_features: pd.DataFrame
    model_artifacts: Dict[str, object]


@dataclass(frozen=True)
class YearExtraction:
    years: List[int]
    min_year: float | None
    max_year: float | None
    mean_year: float | None


OZL_CENTURY_PATTERN = re.compile(
    r"(?:(early|mid|late)\s+)?(?P<century>(\d{1,2}|[ivxlcdm]{1,4}))"
    r"(?:st|nd|rd|th)?\s*(?:century|ct\.?|cent\.|jh\.?|jahrhundert)",
    re.IGNORECASE,
)
OZL_YEAR_PATTERN = re.compile(r"\b\d{3,4}\b")
OZL_YEAR_RANGE_PATTERN = re.compile(r"(\d{3,4})\s*[-/]\s*(\d{2,4})\b")
ORDINAL_SUFFIX_PATTERN = re.compile(r"(\d{1,2})(?:st|nd|rd|th)\b", re.IGNORECASE)
ROMAN_NUMERAL_PATTERN = re.compile(r"\b[ivxlcdm]{1,4}\b", re.IGNORECASE)
OZL_CAPITALIZED_TOKEN_PATTERN = re.compile(
    r"(?:[A-ZÄÖÜ][A-Za-zÄÖÜäöüß'\-]+(?:\s+[A-ZÄÖÜ][A-Za-zÄÖÜäöüß'\-]+){0,2})"
)
DIMENSION_NUMBER_PATTERN = re.compile(r"\d+(?:[.,]\d+)?")
REGION_STOPWORDS = {
    "oil",
    "on",
    "paper",
    "canvas",
    "signed",
    "with",
    "von",
    "und",
    "and",
    "after",
    "style",
    "school",
    "portrait",
    "of",
    "the",
    "ein",
    "eine",
    "etching",
    "engraving",
    "gouache",
    "watercolor",
    "watercolour",
    "ink",
    "drawing",
    "tempera",
}
ROMAN_VALUES = {
    "i": 1,
    "v": 5,
    "x": 10,
    "l": 50,
    "c": 100,
    "d": 500,
    "m": 1000,
}
def _find_project_root() -> Path:
    """Search upwards from this file for pyproject.toml or setup.py and return its parent directory."""
    current = Path(__file__).resolve()
    for parent in [current] + list(current.parents):
        if (parent / "pyproject.toml").is_file() or (parent / "setup.py").is_file():
            return parent
    # Fallback to previous behavior if not found
    return current.parents[3]

PROJECT_ROOT = _find_project_root()
OZL_LOOKUP_CONFIG_PATH = PROJECT_ROOT / "conf" / "base" / "ozl_region_lookup.yml"
OZL_LOOKUP_GENERATED_PATH = PROJECT_ROOT / "data" / "08_reporting" / "ozl" / "ozl_region_lookup.generated.json"
OZL_TOKEN_FREQ_PATH = PROJECT_ROOT / "data" / "08_reporting" / "ozl" / "ozl_token_frequency.json"
_REGION_LOOKUP_CACHE: Dict[str, str] | None = None
_CITY_LOOKUP_CACHE: Dict[str, str] | None = None

logger = logging.getLogger(__name__)


def _load_region_lookup_config() -> Dict[str, str]:
    if not OZL_LOOKUP_CONFIG_PATH.exists():
        return {}
    with OZL_LOOKUP_CONFIG_PATH.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    raw_mapping = data.get("region_lookup", data)
    normalized = {}
    for key, region in raw_mapping.items():
        norm_key = _normalize_region_token(str(key))
        if norm_key:
            normalized[norm_key] = str(region)
    return normalized


def _store_region_lookup_generated(lookup: Dict[str, str]) -> None:
    OZL_LOOKUP_GENERATED_PATH.parent.mkdir(parents=True, exist_ok=True)
    sorted_lookup = dict(sorted(lookup.items()))
    OZL_LOOKUP_GENERATED_PATH.write_text(json.dumps(sorted_lookup, indent=2), encoding="utf-8")


def _log_new_region_tokens(config_lookup: Dict[str, str], runtime_lookup: Dict[str, str]) -> None:
    missing = {
        token: region for token, region in runtime_lookup.items() if token not in config_lookup
    }
    if missing:
        logger.info(
            "Discovered %d OZL region tokens not present in conf/base/ozl_region_lookup.yml. "
            "Review data/08_reporting/ozl/ozl_region_lookup.generated.json to update the configuration.",
            len(missing),
        )


def _normalize_ozl_text(value: str) -> str:
    if not isinstance(value, str):
        return ""

    normalized = unicodedata.normalize("NFKD", value)
    normalized = normalized.encode("ascii", "ignore").decode("ascii")
    normalized = normalized.lower()
    normalized = normalized.replace("&", " and ")

    replacements = {
        r"\bct\b": " century ",
        r"\bct\.\b": " century ",
        r"\bcent\.\b": " century ",
        r"\bcentury\b": " century ",
        r"\bjh\.\b": " century ",
        r"\bjh\b": " century ",
        r"\bjahrhundert\b": " century ",
        r"\bca\.\b": " circa ",
    }
    for pattern, repl in replacements.items():
        normalized = re.sub(pattern, repl, normalized)

    normalized = ORDINAL_SUFFIX_PATTERN.sub(r"\1", normalized)

    # separate tightly coupled digit→letter sequences (e.g., "1950ies")
    normalized = re.sub(r"(\d)([A-Za-zÄÖÜäöüß])", r"\1 \2", normalized)
    normalized = re.sub(r"(\d)\.(?=\s)", r"\1 ", normalized)
    normalized = normalized.replace(" - ", "-")
    normalized = normalized.replace("-", " - ")
    normalized = normalized.replace("/", " / ")
    normalized = re.sub(r"[^\w\s\-/]", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized.strip()


def _century_from_year(year: float | int | None) -> float:
    if year is None or np.isnan(year):
        return np.nan
    return float(((int(year) - 1) // 100) + 1)


def _extract_numeric_years(text: str) -> YearExtraction:
    if not text:
        return YearExtraction([], np.nan, np.nan, np.nan)

    years: set[int] = set()
    for base, suffix in OZL_YEAR_RANGE_PATTERN.findall(text):
        start = int(base)
        years.add(start)

        if len(suffix) >= 3:
            end_value = int(suffix)
        else:
            prefix = base[:-len(suffix)]
            try:
                end_value = int(prefix + suffix)
            except ValueError:
                continue
        years.add(end_value)

    for token in OZL_YEAR_PATTERN.findall(text):
        year = int(token)
        if 100 <= year <= 2100:
            years.add(year)

    if not years:
        return YearExtraction([], np.nan, np.nan, np.nan)

    sorted_years = sorted(years)
    min_year = float(sorted_years[0])
    max_year = float(sorted_years[-1])
    mean_year = float(np.mean(sorted_years))
    return YearExtraction(
        years=sorted_years,
        min_year=min_year,
        max_year=max_year,
        mean_year=mean_year,
    )


def _ensure_region_lookup(series: pd.Series) -> Dict[str, str]:
    global _REGION_LOOKUP_CACHE
    if _REGION_LOOKUP_CACHE is not None:
        return _REGION_LOOKUP_CACHE
    config_lookup = _load_region_lookup_config()
    lookup = _build_region_lookup(series, existing_lookup=config_lookup)
    _store_region_lookup_generated(lookup)
    _log_new_region_tokens(config_lookup, lookup)
    _REGION_LOOKUP_CACHE = lookup
    return lookup


def _strip_accents(value: str) -> str:
    if not value:
        return ""
    return unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode("ascii")


def _normalize_region_token(token: str) -> str:
    ascii_token = _strip_accents(token)
    return re.sub(r"[^a-z]", "", ascii_token.lower())


def _tokenize_region_candidates(text: str) -> List[Tuple[str, str]]:
    if not isinstance(text, str):
        return []
    matches = []
    for match in OZL_CAPITALIZED_TOKEN_PATTERN.finditer(text):
        original = match.group().strip()
        normalized = _normalize_region_token(original)
        if (
            not normalized
            or normalized in REGION_STOPWORDS
            or len(normalized) < 3
        ):
            continue
        matches.append((original, normalized))

    unique: List[Tuple[str, str]] = []
    seen = set()
    for original, normalized in matches:
        if normalized in seen:
            continue
        seen.add(normalized)
        unique.append((original, normalized))
    return unique


def _load_city_lookup() -> Dict[str, str]:
    global _CITY_LOOKUP_CACHE
    if _CITY_LOOKUP_CACHE is not None:
        return _CITY_LOOKUP_CACHE
    if geonamescache is None:
        _CITY_LOOKUP_CACHE = {}
        return _CITY_LOOKUP_CACHE

    cache: Dict[str, str] = {}
    gc = geonamescache.GeonamesCache()
    for entry in gc.get_cities().values():
        country_code = entry.get("countrycode")
        if not country_code:
            continue

        potential_names = {
            entry.get("name"),
            entry.get("asciiname"),
        }
        alternates = entry.get("alternatenames")
        alt_values: List[str] = []
        if isinstance(alternates, str):
            alt_values = [alt.strip() for alt in alternates.split(",") if alt.strip()]
        elif isinstance(alternates, (list, tuple, set)):
            alt_values = [str(alt).strip() for alt in alternates if str(alt).strip()]
        potential_names.update(alt_values[:10])

        for name in potential_names:
            if not name:
                continue
            normalized = _normalize_region_token(name)
            if not normalized:
                continue
            cache.setdefault(normalized, country_code)

    _CITY_LOOKUP_CACHE = cache
    return cache


def _city_country_from_token(token: str) -> str | None:
    lookup = _load_city_lookup()
    if not lookup:
        return None
    normalized = _normalize_region_token(token)
    country_code = lookup.get(normalized)
    if not country_code:
        return None
    if pycountry is not None:
        country = pycountry.countries.get(alpha_2=country_code.upper())
        if country:
            return country.name
    return country_code.upper()


def _roman_to_int(value: str) -> int | None:
    if not value:
        return None
    total = 0
    prev = 0
    for char in value.lower()[::-1]:
        current = ROMAN_VALUES.get(char)
        if current is None:
            return None
        if current < prev:
            total -= current
        else:
            total += current
        prev = current
    return total


def _extract_century_from_text(normalized_text: str) -> float:
    match = OZL_CENTURY_PATTERN.search(normalized_text)
    if not match:
        return np.nan
    token = match.group("century")
    if not token:
        return np.nan
    if token.isdigit():
        return float(token)
    roman_value = _roman_to_int(token)
    if roman_value:
        return float(roman_value)
    return np.nan


def _build_region_lookup(series: pd.Series, existing_lookup: Dict[str, str] | None = None) -> Dict[str, str]:
    lookup: Dict[str, str] = {}
    for key, region in (existing_lookup or {}).items():
        normalized = _normalize_region_token(key)
        if normalized:
            lookup[normalized] = region

    counter: Counter = Counter()
    representatives: Dict[str, str] = {}
    for text in series.fillna(""):
        for original, normalized in _tokenize_region_candidates(text):
            counter[normalized] += 1
            representatives.setdefault(normalized, original)

    most_common = counter.most_common(500)
    OZL_TOKEN_FREQ_PATH.parent.mkdir(parents=True, exist_ok=True)
    OZL_TOKEN_FREQ_PATH.write_text(
        json.dumps([(token, count) for token, count in most_common], indent=2)
    )

    for normalized, _ in most_common:
        if normalized in lookup:
            continue
        representative = representatives.get(normalized, normalized)
        region = _infer_region_from_token(representative, lookup)
        if region:
            lookup[normalized] = region
    return lookup


def _infer_region_from_token(token: str, configured_lookup: Dict[str, str]) -> str | None:
    normalized = _normalize_region_token(token)
    lowered = normalized

    if normalized in configured_lookup:
        return configured_lookup[normalized]

    if pycountry is not None:
        try:
            matches = pycountry.countries.search_fuzzy(token)
            if matches:
                return matches[0].name
        except (LookupError, AttributeError):
            pass
        stripped = _strip_accents(token)
        if stripped and stripped != token:
            try:
                matches = pycountry.countries.search_fuzzy(stripped)
                if matches:
                    return matches[0].name
            except (LookupError, AttributeError):
                pass

    city_region = _city_country_from_token(token)
    if city_region:
        return city_region

    for keyword, region in configured_lookup.items():
        if keyword and keyword in lowered:
            return region

    return None


def _resolve_region(text: str, lookup: Dict[str, str]) -> str:
    if not isinstance(text, str) or not text.strip():
        return "Other"
    for original, normalized in _tokenize_region_candidates(text):
        if normalized in lookup:
            return lookup[normalized]
        inferred = _infer_region_from_token(original, lookup)
        if inferred:
            lookup[normalized] = inferred
            return inferred

    normalized_text = _normalize_ozl_text(text)
    for token in normalized_text.split():
        normalized = _normalize_region_token(token)
        if normalized in lookup:
            return lookup[normalized]
    return "Other"


def _extract_ozl_features(series: pd.Series) -> pd.DataFrame:
    lookup = _ensure_region_lookup(series)
    rows = []
    for raw in series.fillna(""):
        normalized = _normalize_ozl_text(raw)
        if not normalized:
            rows.append({"ozl_year": np.nan, "ozl_century": np.nan, "ozl_region": "Other"})
            continue
        year_info = _extract_numeric_years(normalized)
        if year_info.years:
            century = _century_from_year(year_info.min_year)
            year_value = year_info.mean_year
        else:
            century = _extract_century_from_text(normalized)
            year_value = np.nan
        region = _resolve_region(raw, lookup)
        rows.append(
            {
                "ozl_year": year_value,
                "ozl_century": century,
                "ozl_region": region,
            }
        )
    return pd.DataFrame(rows)


def _parse_dimension_values(text: str) -> List[float]:
    if not isinstance(text, str):
        return []
    numbers: List[float] = []
    for match in DIMENSION_NUMBER_PATTERN.findall(text):
        cleaned = match.replace(",", ".")
        try:
            numbers.append(float(cleaned))
        except ValueError:
            continue
    return numbers


def _extract_dimension_features(series: pd.Series) -> pd.DataFrame:
    rows = []
    for raw in series.fillna(""):
        numbers = _parse_dimension_values(raw)
        count = float(len(numbers))
        volume = float(np.prod(numbers)) if numbers else np.nan
        rows.append(
            {
                "dimensions_value_count": count,
                "dimensions_volume": volume,
            }
        )
    df = pd.DataFrame(rows)
    df["dimensions_value_count"] = df["dimensions_value_count"].astype(np.float64, copy=False)
    df["dimensions_volume"] = df["dimensions_volume"].astype(np.float64, copy=False)
    return df


def build_structured_feature_set(
    train: pd.DataFrame,
    val: pd.DataFrame,
    config: Dict,
) -> StructuredFeatureResult:
    if not config:
        raise ValueError("Structured feature configuration must be provided.")
    if "recency_fill_value" not in config:
        raise ValueError("`structured.recency_fill_value` is missing from the configuration.")

    recency_fill = float(config["recency_fill_value"])

    combined = _prepare_combined_frame(train, val)

    combined, user_cols = _add_user_history_features(combined, recency_fill)
    combined, global_cols = _add_global_features(combined)

    train_mask = combined["__split"] == "train"
    val_mask = ~train_mask

    # Keep Interaction so label columns remain available downstream.
    drop_cols = ["__split", "__customer_key", "__item_key"]
    train_features = combined.loc[train_mask].drop(columns=drop_cols, errors="ignore").reset_index(drop=True)
    val_features = combined.loc[val_mask].drop(columns=drop_cols, errors="ignore").reset_index(drop=True)

    return StructuredFeatureResult(
        train_features=train_features,
        val_features=val_features,
        user_feature_columns=user_cols,
        item_feature_columns=[],
        global_feature_columns=global_cols,
    )


def generate_text_embeddings(
    train: pd.DataFrame,
    val: pd.DataFrame,
    config: Dict,
) -> TextEmbeddingResult:
    cfg = _normalise_text_config(config)

    text_column = cfg["text_column"]
    fallback_column = cfg.get("fallback_text_column")

    train_copy = train.copy()
    val_copy = val.copy()

    def _compose_text(df: pd.DataFrame) -> pd.Series:
        primary = df.get(text_column, pd.Series(index=df.index, dtype=object)).fillna("")
        if fallback_column and fallback_column in df.columns:
            fallback = df[fallback_column].fillna("")
            empty_mask = primary.str.len() == 0
            primary.loc[empty_mask] = fallback.loc[empty_mask]
        return primary.astype(str)

    train_text = _compose_text(train_copy)
    val_text = _compose_text(val_copy)

    method = cfg.get("method", "tfidf_svd")
    if method != "tfidf_svd":
        raise ValueError(f"Unsupported text embedding method '{method}'.")

    tfidf_params = cfg.get("tfidf", {})
    svd_params = cfg.get("svd", {})

    vectorizer = TfidfVectorizer(**tfidf_params)
    vectorizer.fit(train_text)
    train_tfidf = vectorizer.transform(train_text)
    val_tfidf = vectorizer.transform(val_text)

    feature_count = max(train_tfidf.shape[1], 1)
    sample_count = max(train_tfidf.shape[0], 1)
    max_components = max(1, min(max(feature_count - 1, 1), max(sample_count - 1, 1)))
    requested_components = int(svd_params["n_components"])
    effective_components = min(requested_components, max_components)
    if effective_components < 1:
        effective_components = 1

    svd_params = {**svd_params, "n_components": effective_components}
    svd = TruncatedSVD(**svd_params)
    svd.fit(train_tfidf)

    train_embeddings = svd.transform(train_tfidf).astype(np.float64, copy=False)
    val_embeddings = svd.transform(val_tfidf).astype(np.float64, copy=False)

    pipeline = SklearnPipeline(
        steps=[
            ("tfidf", vectorizer),
            ("svd", svd),
        ]
    )

    component_count = train_embeddings.shape[1]
    column_names = [f"text_emb_{i:03d}" for i in range(component_count)]

    train_embedding_df = pd.DataFrame(train_embeddings, columns=column_names, index=train_copy.index)
    val_embedding_df = pd.DataFrame(val_embeddings, columns=column_names, index=val_copy.index)

    train_aug = pd.concat([train_copy.reset_index(drop=True), train_embedding_df.reset_index(drop=True)], axis=1)
    val_aug = pd.concat([val_copy.reset_index(drop=True), val_embedding_df.reset_index(drop=True)], axis=1)

    artifacts = {
        "sklearn_pipeline": pipeline,
        "text_column": text_column,
        "fallback_text_column": fallback_column,
        "column_names": column_names,
    }

    return TextEmbeddingResult(
        train_features=train_aug,
        val_features=val_aug,
        model_artifacts=artifacts,
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _prepare_combined_frame(train: pd.DataFrame, val: pd.DataFrame) -> pd.DataFrame:
    train_copy = train.copy()
    train_copy["__split"] = "train"
    val_copy = val.copy()
    val_copy["__split"] = "val"

    combined = pd.concat([train_copy, val_copy], ignore_index=True, sort=False)
    combined = combined.sort_values(
        ["Auction Date", "Auction ID", "Customer ID", "Item ID"],
        kind="mergesort",
    ).reset_index(drop=True)

    if "Customer ID" in combined.columns:
        combined = combined[combined["Customer ID"].notna()].reset_index(drop=True)

    combined["__customer_key"] = (
        combined["Customer ID"]
        .fillna(-1)
        .astype("int64")
    )
    combined["__item_key"] = combined["Item ID"].astype(str)
    return combined


def _add_user_history_features(df: pd.DataFrame, recency_fill: float) -> Tuple[pd.DataFrame, List[str]]:
    user_key = df["__customer_key"]

    interaction_int = df["Interaction"].astype(int)
    sold_int = df["Sold"].astype(int)
    inquiry_int = df["Inquiry"].astype(int)
    prebid_int = df["PreBid"].astype(int)

    user_prev_interactions = interaction_int.groupby(user_key).cumsum() - interaction_int
    user_prev_sold = sold_int.groupby(user_key).cumsum() - sold_int
    user_prev_inquiry = inquiry_int.groupby(user_key).cumsum() - inquiry_int
    user_prev_prebid = prebid_int.groupby(user_key).cumsum() - prebid_int

    df["user_prev_interaction_count"] = user_prev_interactions
    df["user_prev_sold_count"] = user_prev_sold
    df["user_prev_inquiry_count"] = user_prev_inquiry
    df["user_prev_prebid_count"] = user_prev_prebid

    df["user_prev_positive_events"] = (
        user_prev_sold + user_prev_inquiry + user_prev_prebid
    )

    user_last_interaction = df.groupby(user_key)["Auction Date"].shift(1)
    timedelta = df["Auction Date"] - user_last_interaction
    df["user_days_since_last_interaction"] = (
        timedelta.dt.total_seconds().div(86400.0).fillna(recency_fill)
    )

    user_first_interaction = (
        df.groupby(user_key)["Auction Date"]
        .cummin()
    )
    df["user_days_since_first_interaction"] = (
        (df["Auction Date"] - user_first_interaction).dt.total_seconds().div(86400.0).fillna(recency_fill)
    )

    df["user_interaction_rate"] = np.where(
        (df["user_prev_interaction_count"] + 1) > 0,
        (df["user_prev_positive_events"] + df["Interaction"].astype(int))
        / (df["user_prev_interaction_count"] + 1),
        0.0,
    )

    df["user_top_category"] = _running_user_top_category(
        df["__customer_key"], df["Category"]
    )

    user_numeric_columns = [
        "user_prev_interaction_count",
        "user_prev_sold_count",
        "user_prev_inquiry_count",
        "user_prev_prebid_count",
        "user_prev_positive_events",
        "user_days_since_last_interaction",
        "user_days_since_first_interaction",
        "user_interaction_rate",
    ]
    df[user_numeric_columns] = df[user_numeric_columns].astype(np.float64)

    user_feature_columns = [
        "user_prev_interaction_count",
        "user_prev_sold_count",
        "user_prev_inquiry_count",
        "user_prev_prebid_count",
        "user_prev_positive_events",
        "user_days_since_last_interaction",
        "user_days_since_first_interaction",
        "user_interaction_rate",
        "user_top_category",
    ]
    return df, user_feature_columns


def _running_user_top_category(user_keys: pd.Series, categories: pd.Series) -> pd.Series:
    """
    Compute the most frequent category for each user up to each interaction (leakage-safe).

    Args:
        user_keys (pd.Series): Series of user identifiers.
        categories (pd.Series): Series of item categories.

    Returns:
        pd.Series: Series containing the user's top category at each point, or "Unknown" if no prior history.
    """
    filled = categories.fillna("Unknown")

    def _per_group(group: pd.Series) -> pd.Series:
        counts: Counter = Counter()
        outputs: List[str] = []
        for cat in group:
            if counts:
                top_cat = max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0]
            else:
                top_cat = "Unknown"
            outputs.append(top_cat)
            counts[cat] += 1
        return pd.Series(outputs, index=group.index)

    return filled.groupby(user_keys, group_keys=False).apply(_per_group)


def _add_global_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    df["auction_lot_count"] = df.groupby("Auction ID")["Item ID"].transform("nunique")
    df["estimate_midpoint"] = (
        df["Lower Estimate Price"] + df["Upper Estimate Price"]
    ) / 2.0
    df["estimate_spread"] = df["Upper Estimate Price"] - df["Lower Estimate Price"]
    df["estimate_relative_spread"] = np.where(
        df["estimate_midpoint"].abs() > 0,
        df["estimate_spread"] / df["estimate_midpoint"].replace({0: np.nan}),
        0.0,
    )

    df["has_hammer_price"] = df["Hammer Price"].notna()

    ozl_series = df.get("OZL")
    if ozl_series is None:
        ozl_series = pd.Series(index=df.index, dtype=object)
    ozl_df = _extract_ozl_features(ozl_series)
    for column in ozl_df.columns:
        df[column] = ozl_df[column]

    dimensions_series = df.get("Dimensions")
    if dimensions_series is None:
        dimensions_series = pd.Series(index=df.index, dtype=object)
    dimensions_df = _extract_dimension_features(dimensions_series)
    df["dimensions_value_count"] = dimensions_df["dimensions_value_count"]
    df["dimensions_volume"] = dimensions_df["dimensions_volume"]
    df = df.drop(columns=["OZL", "Dimensions"], errors="ignore")

    global_numeric_columns = [
        "auction_lot_count",
        "estimate_midpoint",
        "estimate_spread",
        "estimate_relative_spread",
        "ozl_year",
        "ozl_century",
        "dimensions_value_count",
        "dimensions_volume",
    ]
    df[global_numeric_columns] = df[global_numeric_columns].astype(np.float64)

    global_feature_columns = [
        "auction_lot_count",
        "estimate_midpoint",
        "estimate_spread",
        "estimate_relative_spread",
        "has_hammer_price",
        "ozl_year",
        "ozl_century",
        "ozl_region",
        "dimensions_value_count",
        "dimensions_volume",
    ]
    return df, global_feature_columns


def _normalise_text_config(config: Dict) -> Dict:
    if not config:
        raise ValueError("Text embedding configuration must be provided.")

    required_root_keys = {"method", "text_column", "tfidf", "svd"}
    missing_root = required_root_keys - config.keys()
    if missing_root:
        raise ValueError(
            f"Text embedding configuration missing keys: {sorted(missing_root)}"
        )

    cfg: Dict[str, Dict] = {
        "method": config["method"],
        "text_column": config["text_column"],
        "fallback_text_column": config.get("fallback_text_column"),
        "tfidf": dict(config.get("tfidf", {})),
        "svd": dict(config.get("svd", {})),
    }

    ngram_range = cfg["tfidf"].get("ngram_range")
    if isinstance(ngram_range, list):
        cfg["tfidf"]["ngram_range"] = tuple(ngram_range)

    if "n_components" not in cfg["svd"]:
        raise ValueError("`text_embeddings.svd.n_components` must be provided in the configuration.")

    return cfg
