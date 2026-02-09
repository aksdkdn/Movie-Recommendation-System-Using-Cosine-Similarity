from __future__ import annotations

import argparse
import ast
import json
import re
from datetime import timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

TMDB_POSTER_BASE = "https://image.tmdb.org/t/p/w500"
REQUIRED_COLUMNS = [
    "id",
    "title",
    "overview",
    "genres",
    "vote_average",
    "release_date",
    "poster_path",
]
INTERACTION_COLUMNS = [
    "user_id",
    "movie_id",
    "rating",
    "completion_ratio",
    "liked",
    "timestamp",
    "device",
    "locale",
]


def parse_args() -> argparse.Namespace:
    # 전처리 파이프라인의 입력/출력/하이퍼파라미터를 CLI로 받는다.
    parser = argparse.ArgumentParser(description="Prepare hybrid recommendation artifacts")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/movies_metadata.csv"),
        help="Path to movies_metadata.csv",
    )
    parser.add_argument(
        "--interactions",
        type=Path,
        default=Path("data/raw/user_interactions.csv"),
        help="Path to user interactions CSV (optional)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed"),
        help="Directory to store processed artifacts",
    )
    parser.add_argument(
        "--neighbors",
        type=int,
        default=20,
        help="Number of neighbors to precompute per movie",
    )
    parser.add_argument(
        "--max-features",
        type=int,
        default=20000,
        help="Maximum TF-IDF vocabulary size",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for synthetic interaction generation",
    )
    return parser.parse_args()


def utc_now_naive() -> pd.Timestamp:
    # timezone 없는(naive) UTC 시각으로 통일해 연산 혼선을 줄인다.
    now = pd.Timestamp.utcnow()
    if now.tzinfo is not None:
        return now.tz_convert(None)
    return now


def minmax_scale(values: pd.Series) -> pd.Series:
    # 0~1 범위 정규화 유틸.
    # 값이 모두 같을 때(분모 0)도 안전하게 처리한다.
    values = values.astype(float)
    if values.empty:
        return values
    min_value = float(values.min())
    max_value = float(values.max())
    if max_value <= min_value:
        if max_value <= 0:
            return pd.Series(np.zeros(len(values)), index=values.index)
        return pd.Series(np.ones(len(values)), index=values.index)
    return (values - min_value) / (max_value - min_value)


def parse_genres(raw: object) -> str:
    # 문자열 형태의 장르 JSON을 "action drama ..." 토큰 문자열로 변환.
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return ""
    raw_text = str(raw).strip()
    if not raw_text:
        return ""

    try:
        parsed = ast.literal_eval(raw_text)
    except (SyntaxError, ValueError):
        return ""

    if not isinstance(parsed, list):
        return ""

    names: list[str] = []
    for item in parsed:
        if isinstance(item, dict):
            name = str(item.get("name", "")).strip().lower()
            if name:
                names.append(name)
    return " ".join(names)


def normalize_text(value: object) -> str:
    # 검색/벡터화를 위해 텍스트를 소문자/공백 기준으로 정리한다.
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    text = str(value).lower().strip()
    # Keep English, digits, and Hangul so Korean titles/overview remain searchable.
    text = re.sub(r"[^a-z0-9가-힣\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def normalize_poster_url(path_value: object) -> str:
    # TMDB poster_path를 절대 URL로 정규화.
    if path_value is None or (isinstance(path_value, float) and np.isnan(path_value)):
        return ""
    path = str(path_value).strip()
    if not path:
        return ""
    if path.startswith("http://") or path.startswith("https://"):
        return path
    if path.startswith("/"):
        return f"{TMDB_POSTER_BASE}{path}"
    return f"{TMDB_POSTER_BASE}/{path}"


def load_and_clean_movies(input_path: Path) -> pd.DataFrame:
    # 원본 영화 CSV를 읽어 학습/서빙용 컬럼으로 정제한다.
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    df = pd.read_csv(input_path, low_memory=False)
    missing_columns = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing columns in input CSV: {missing_columns}")

    df = df[REQUIRED_COLUMNS].copy()
    df["movie_id"] = pd.to_numeric(df["id"], errors="coerce")
    df = df.dropna(subset=["movie_id", "title", "overview"]).copy()

    df["movie_id"] = df["movie_id"].astype(int)
    df = df.drop_duplicates(subset=["movie_id"]).reset_index(drop=True)

    df["genres_clean"] = df["genres"].map(parse_genres)
    df["primary_genre"] = df["genres_clean"].str.split().str[0].fillna("unknown")
    df["title_clean"] = df["title"].map(normalize_text)
    df["overview_clean"] = df["overview"].map(normalize_text)
    df["content"] = (
        df["title_clean"] + " " + df["overview_clean"] + " " + df["genres_clean"]
    ).str.strip()

    df["vote_average"] = pd.to_numeric(df["vote_average"], errors="coerce").fillna(0.0)
    df["release_date"] = df["release_date"].fillna("").astype(str)
    df["poster_url"] = df["poster_path"].map(normalize_poster_url)
    df = df[df["content"].str.len() > 0].reset_index(drop=True)

    if len(df) < 2:
        raise ValueError("At least 2 valid movies are required to build recommendations.")

    return df


def synthesize_interactions(movies_df: pd.DataFrame, seed: int) -> pd.DataFrame:
    # 실제 사용자 로그가 없을 때 학습용 synthetic interactions를 생성한다.
    rng = np.random.default_rng(seed)
    movie_ids = movies_df["movie_id"].to_numpy()
    vote_map = dict(zip(movies_df["movie_id"].tolist(), movies_df["vote_average"].tolist()))

    user_count = max(50, len(movie_ids) * 5)
    now = utc_now_naive()
    records: list[dict[str, object]] = []

    devices = ["mobile", "web", "tv"]
    locales = ["ko-KR", "en-US", "ja-JP"]

    for user_number in range(1, user_count + 1):
        user_id = f"u{user_number:04d}"
        watch_count = int(rng.integers(4, 13))
        selected = rng.choice(movie_ids, size=min(watch_count, len(movie_ids)), replace=False)

        for movie_id in selected:
            base_vote = float(vote_map.get(int(movie_id), 6.0))
            rating = float(np.clip(rng.normal(base_vote / 2.0, 0.8), 1.0, 5.0))
            completion_ratio = float(np.clip(rng.beta(2.3, 1.5), 0.05, 1.0))
            liked = int(rating >= 3.8 or completion_ratio >= 0.85)
            days_ago = int(rng.integers(0, 120))
            timestamp = now - timedelta(days=days_ago, hours=int(rng.integers(0, 24)))
            records.append(
                {
                    "user_id": user_id,
                    "movie_id": int(movie_id),
                    "rating": round(rating, 2),
                    "completion_ratio": round(completion_ratio, 4),
                    "liked": liked,
                    "timestamp": timestamp.isoformat(),
                    "device": str(rng.choice(devices, p=[0.45, 0.35, 0.2])),
                    "locale": str(rng.choice(locales, p=[0.55, 0.3, 0.15])),
                }
            )

    return pd.DataFrame.from_records(records, columns=INTERACTION_COLUMNS)


def prepare_interactions(raw: pd.DataFrame, movies_df: pd.DataFrame) -> pd.DataFrame:
    # 입력 상호작용 CSV 스키마가 달라도 자동 매핑/정규화한다.
    df = raw.copy()
    columns_lower = {col.lower(): col for col in df.columns}

    def get_col(*names: str) -> str | None:
        for name in names:
            if name.lower() in columns_lower:
                return columns_lower[name.lower()]
        return None

    rename_map: dict[str, str] = {}
    mapping_rules = {
        "user_id": ("user_id", "userid", "user"),
        "movie_id": ("movie_id", "movieid", "id", "tmdb_id"),
        "rating": ("rating", "score"),
        "completion_ratio": ("completion_ratio", "watch_ratio", "completion", "watched_ratio"),
        "liked": ("liked", "is_liked", "favorite"),
        "timestamp": ("timestamp", "created_at", "event_time", "datetime"),
        "device": ("device", "device_type"),
        "locale": ("locale", "language"),
    }

    for target, candidates in mapping_rules.items():
        source = get_col(*candidates)
        if source:
            rename_map[source] = target

    df = df.rename(columns=rename_map)

    for column in INTERACTION_COLUMNS:
        if column not in df.columns:
            df[column] = np.nan

    df["movie_id"] = pd.to_numeric(df["movie_id"], errors="coerce")
    df = df.dropna(subset=["movie_id"]).copy()
    df["movie_id"] = df["movie_id"].astype(int)

    valid_movie_ids = set(movies_df["movie_id"].tolist())
    df = df[df["movie_id"].isin(valid_movie_ids)].copy()

    df["user_id"] = df["user_id"].fillna("anonymous").astype(str)

    vote_map = dict(zip(movies_df["movie_id"].tolist(), movies_df["vote_average"].tolist()))
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df["rating"] = df.apply(
        lambda row: row["rating"] if pd.notna(row["rating"]) else float(vote_map.get(int(row["movie_id"]), 6.0)) / 2.0,
        axis=1,
    )
    df["rating"] = df["rating"].clip(1.0, 5.0)

    df["completion_ratio"] = pd.to_numeric(df["completion_ratio"], errors="coerce").fillna(0.7)
    df["completion_ratio"] = df["completion_ratio"].clip(0.0, 1.0)

    if df["liked"].isna().all():
        df["liked"] = (df["rating"] >= 3.8).astype(int)
    else:
        df["liked"] = pd.to_numeric(df["liked"], errors="coerce").fillna((df["rating"] >= 3.8).astype(float))
        df["liked"] = (df["liked"] >= 0.5).astype(int)

    timestamp_series = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
    timestamp_series = timestamp_series.dt.tz_convert(None)
    fallback_now = utc_now_naive()
    fallback_series = pd.Series(
        [fallback_now - timedelta(days=i % 90) for i in range(len(df))],
        index=df.index,
        dtype="datetime64[ns]",
    )
    df["timestamp"] = timestamp_series.fillna(fallback_series)

    df["device"] = df["device"].fillna("web").astype(str)
    df["locale"] = df["locale"].fillna("ko-KR").astype(str)

    return df[INTERACTION_COLUMNS].reset_index(drop=True)


def load_or_create_interactions(interactions_path: Path, movies_df: pd.DataFrame, seed: int) -> pd.DataFrame:
    # 1) 파일이 있으면 읽고 보정
    # 2) 비었거나 없으면 synthetic 생성
    if interactions_path.exists():
        raw = pd.read_csv(interactions_path, low_memory=False)
        interactions = prepare_interactions(raw, movies_df)
        if len(interactions) > 0:
            return interactions
    return synthesize_interactions(movies_df, seed)


def compute_implicit_scores(interactions: pd.DataFrame) -> pd.DataFrame:
    # 평점/완주/좋아요/최신성 신호를 결합해 implicit_score를 만든다.
    df = interactions.copy()
    timestamp_series = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
    df["timestamp"] = timestamp_series.dt.tz_convert(None).fillna(utc_now_naive())

    rating_signal = (df["rating"] / 5.0).clip(0.0, 1.0)
    completed_signal = (df["completion_ratio"] >= 0.9).astype(float)
    liked_signal = df["liked"].astype(float).clip(0.0, 1.0)

    now = utc_now_naive()
    recency_days = (now - df["timestamp"]).dt.days.astype(float).clip(lower=0.0)
    recency_decay = 1.0 / (1.0 + (recency_days / 30.0))

    implicit_score = (
        0.35 * completed_signal
        + 0.25 * liked_signal
        + 0.25 * rating_signal
        + 0.15 * df["completion_ratio"].clip(0.0, 1.0)
    )
    df["implicit_score"] = (implicit_score * (0.8 + 0.2 * recency_decay)).clip(0.0, 1.0)
    return df


def build_neighbors(matrix, neighbor_size: int) -> tuple[np.ndarray, np.ndarray]:
    # 코사인 거리 기반 근접 이웃 계산 (콘텐츠/협업 공통 유틸).
    row_count = matrix.shape[0]
    effective_neighbors = min(neighbor_size + 1, row_count)

    nn = NearestNeighbors(n_neighbors=effective_neighbors, metric="cosine", algorithm="brute")
    nn.fit(matrix)
    distances, indices = nn.kneighbors(matrix, return_distance=True)

    output_indices = np.full((row_count, neighbor_size), -1, dtype=np.int32)
    output_scores = np.zeros((row_count, neighbor_size), dtype=np.float32)

    for row_idx in range(row_count):
        fill_idx = 0
        for col_idx, neighbor_idx in enumerate(indices[row_idx]):
            if neighbor_idx == row_idx:
                continue
            if fill_idx >= neighbor_size:
                break
            similarity = max(0.0, 1.0 - float(distances[row_idx][col_idx]))
            output_indices[row_idx][fill_idx] = int(neighbor_idx)
            output_scores[row_idx][fill_idx] = similarity
            fill_idx += 1

    return output_indices, output_scores


def build_collaborative_neighbors(
    movies_df: pd.DataFrame,
    interactions: pd.DataFrame,
    neighbor_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    # 사용자-영화 상호작용 행렬을 기반으로 아이템-아이템 협업 이웃 생성.
    movie_count = len(movies_df)
    output_indices = np.full((movie_count, neighbor_size), -1, dtype=np.int32)
    output_scores = np.zeros((movie_count, neighbor_size), dtype=np.float32)

    if interactions.empty:
        return output_indices, output_scores

    movie_index_map = {movie_id: idx for idx, movie_id in enumerate(movies_df["movie_id"].tolist())}

    pivot = interactions.pivot_table(
        index="user_id",
        columns="movie_id",
        values="implicit_score",
        aggfunc="mean",
        fill_value=0.0,
    )

    if pivot.shape[0] < 2 or pivot.shape[1] < 2:
        return output_indices, output_scores

    item_matrix = pivot.T
    item_ids = item_matrix.index.tolist()

    idx_matrix, score_matrix = build_neighbors(item_matrix.values, neighbor_size)

    for item_row, movie_id in enumerate(item_ids):
        target_idx = movie_index_map.get(int(movie_id))
        if target_idx is None:
            continue

        for col in range(neighbor_size):
            neighbor_row = int(idx_matrix[item_row][col])
            if neighbor_row < 0 or neighbor_row >= len(item_ids):
                continue
            neighbor_movie_id = int(item_ids[neighbor_row])
            neighbor_idx = movie_index_map.get(neighbor_movie_id)
            if neighbor_idx is None:
                continue
            output_indices[target_idx][col] = neighbor_idx
            output_scores[target_idx][col] = float(score_matrix[item_row][col])

    return output_indices, output_scores


def compute_behavior_features(movies_df: pd.DataFrame, interactions: pd.DataFrame) -> pd.DataFrame:
    # 인기/완주/좋아요/최근추세/평점 신호를 집계해 behavior_score를 계산.
    base = movies_df[["movie_id"]].copy()

    if interactions.empty:
        base["total_interactions"] = 0
        base["popularity_score"] = 0.0
        base["completion_rate"] = 0.0
        base["like_rate"] = 0.0
        base["recent_trend"] = 0.0
        base["rating_signal"] = 0.0
        base["behavior_score"] = 0.0
        return base

    grouped = interactions.groupby("movie_id").agg(
        total_interactions=("movie_id", "size"),
        completion_rate=("completion_ratio", "mean"),
        like_rate=("liked", "mean"),
        avg_rating=("rating", "mean"),
    )

    now = utc_now_naive()
    recent_window = now - timedelta(days=14)
    recent_count = (
        interactions[interactions["timestamp"] >= recent_window]
        .groupby("movie_id")
        .size()
        .rename("recent_interactions")
    )

    grouped = grouped.join(recent_count, how="left")
    grouped["recent_interactions"] = grouped["recent_interactions"].fillna(0)

    grouped["popularity_score"] = minmax_scale(grouped["total_interactions"])
    grouped["recent_trend"] = minmax_scale(grouped["recent_interactions"])
    grouped["rating_signal"] = (grouped["avg_rating"].fillna(0.0) / 5.0).clip(0.0, 1.0)
    grouped["completion_rate"] = grouped["completion_rate"].fillna(0.0).clip(0.0, 1.0)
    grouped["like_rate"] = grouped["like_rate"].fillna(0.0).clip(0.0, 1.0)

    grouped["behavior_score"] = (
        0.35 * grouped["popularity_score"]
        + 0.2 * grouped["completion_rate"]
        + 0.15 * grouped["like_rate"]
        + 0.15 * grouped["recent_trend"]
        + 0.15 * grouped["rating_signal"]
    ).clip(0.0, 1.0)

    output = base.merge(
        grouped[
            [
                "total_interactions",
                "popularity_score",
                "completion_rate",
                "like_rate",
                "recent_trend",
                "rating_signal",
                "behavior_score",
            ]
        ],
        left_on="movie_id",
        right_index=True,
        how="left",
    )

    return output.fillna(0)


def persist_artifacts(
    movies_df: pd.DataFrame,
    vectorizer: TfidfVectorizer,
    content_neighbor_indices: np.ndarray,
    content_neighbor_scores: np.ndarray,
    cf_neighbor_indices: np.ndarray,
    cf_neighbor_scores: np.ndarray,
    behavior_features: pd.DataFrame,
    interactions: pd.DataFrame,
    output_dir: Path,
) -> None:
    # 추천 서버가 바로 사용할 수 있도록 모든 산출물을 파일로 저장한다.
    output_dir.mkdir(parents=True, exist_ok=True)

    movies_output = movies_df[
        [
            "movie_id",
            "title",
            "overview",
            "genres_clean",
            "primary_genre",
            "vote_average",
            "release_date",
            "poster_url",
        ]
    ].rename(columns={"genres_clean": "genres"})

    movies_output.to_csv(output_dir / "movies.csv", index=False)

    id_to_index = {str(movie_id): idx for idx, movie_id in enumerate(movies_output["movie_id"].tolist())}
    with (output_dir / "id_to_index.json").open("w", encoding="utf-8") as f:
        json.dump(id_to_index, f, ensure_ascii=False)

    np.save(output_dir / "neighbor_indices.npy", content_neighbor_indices)
    np.save(output_dir / "neighbor_scores.npy", content_neighbor_scores)
    np.save(output_dir / "content_neighbor_indices.npy", content_neighbor_indices)
    np.save(output_dir / "content_neighbor_scores.npy", content_neighbor_scores)

    np.save(output_dir / "cf_neighbor_indices.npy", cf_neighbor_indices)
    np.save(output_dir / "cf_neighbor_scores.npy", cf_neighbor_scores)

    behavior_features.to_csv(output_dir / "behavior_features.csv", index=False)
    interactions.to_csv(output_dir / "interactions.csv", index=False)

    joblib.dump(vectorizer, output_dir / "tfidf_vectorizer.joblib")

    metadata = {
        "movie_count": int(len(movies_output)),
        "neighbor_count": int(content_neighbor_indices.shape[1]),
        "features": int(len(vectorizer.get_feature_names_out())),
        "interaction_count": int(len(interactions)),
        "hybrid_components": [
            "content_similarity",
            "collaborative_filtering",
            "behavior_signals",
            "context_aware_boost",
            "ranking_model",
            "re_ranking_diversity",
            "ab_experiment",
        ],
    }
    with (output_dir / "artifact_meta.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)


def main() -> None:
    # 파이프라인 실행 순서:
    # 데이터 정제 -> 콘텐츠 이웃 -> 상호작용/암묵점수 -> 협업 이웃 -> 행동 피처 -> 파일 저장
    args = parse_args()

    movies_df = load_and_clean_movies(args.input)

    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=args.max_features,
        ngram_range=(1, 2),
        min_df=1,
    )
    tfidf_matrix = vectorizer.fit_transform(movies_df["content"])

    content_neighbor_indices, content_neighbor_scores = build_neighbors(tfidf_matrix, args.neighbors)

    interactions = load_or_create_interactions(args.interactions, movies_df, args.seed)
    interactions = compute_implicit_scores(interactions)

    cf_neighbor_indices, cf_neighbor_scores = build_collaborative_neighbors(
        movies_df,
        interactions,
        args.neighbors,
    )
    behavior_features = compute_behavior_features(movies_df, interactions)

    persist_artifacts(
        movies_df=movies_df,
        vectorizer=vectorizer,
        content_neighbor_indices=content_neighbor_indices,
        content_neighbor_scores=content_neighbor_scores,
        cf_neighbor_indices=cf_neighbor_indices,
        cf_neighbor_scores=cf_neighbor_scores,
        behavior_features=behavior_features,
        interactions=interactions,
        output_dir=args.output_dir,
    )

    print(f"Prepared {len(movies_df)} movies")
    print(f"Prepared {len(interactions)} user interactions")
    print(f"Artifacts saved to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
