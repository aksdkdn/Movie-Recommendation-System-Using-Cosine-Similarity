from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

import numpy as np
import pandas as pd

# 줄거리 키워드 비교 시 의미가 약한 불용어 목록.
# (영어 + 한국어를 함께 넣어서 다국어 텍스트를 처리)
PLOT_STOPWORDS = {
    "the",
    "a",
    "an",
    "and",
    "or",
    "of",
    "to",
    "in",
    "on",
    "for",
    "with",
    "at",
    "by",
    "from",
    "is",
    "are",
    "was",
    "were",
    "it",
    "this",
    "that",
    "as",
    "be",
    "his",
    "her",
    "their",
    "movie",
    "film",
    "story",
    "about",
    "하는",
    "그리고",
    "하지만",
    "에서",
    "으로",
    "에게",
    "그녀",
    "그들",
    "영화",
    "이야기",
}


class RecommenderLoadError(RuntimeError):
    # 모델 아티팩트 로드 실패를 명시적으로 구분하기 위한 커스텀 예외.
    pass


@dataclass
class UserProfile:
    # 사용자 이력 기반 개인화 특징.
    seen_movie_ids: set[int]
    genre_preferences: dict[str, float]


@dataclass
class RecommendationContext:
    # 요청 시점 컨텍스트(디바이스/로케일/시간/A-B 변형).
    user_id: str | None
    device: str
    locale: str
    hour_of_day: int
    seen_movie_ids: set[int]
    variant: str


class MovieRecommender:
    def __init__(self, data_dir: Path):
        # 클래스 인스턴스가 생성되면 즉시 아티팩트를 로드한다.
        # API 요청 시 매번 파일을 읽지 않아서 응답이 빨라진다.
        self.data_dir = data_dir
        self.model_name = "HybridMovieRanker"
        self.model_version = "2.0.0"
        self._event_lock = Lock()
        self._runtime_events: list[dict] = []
        self._load()

    def _load(self) -> None:
        # 추천에 필요한 정적 아티팩트(영화/이웃/행동지표/이벤트)를 메모리에 적재.
        movies_path = self.data_dir / "movies.csv"
        id_to_index_path = self.data_dir / "id_to_index.json"

        required = [movies_path, id_to_index_path]
        missing = [str(p) for p in required if not p.exists()]
        if missing:
            joined = ", ".join(missing)
            raise RecommenderLoadError(
                f"Required artifacts are missing: {joined}. "
                "Run backend/scripts/prepare_data.py first."
            )

        self.movies = pd.read_csv(movies_path)
        self.movies["movie_id"] = self.movies["movie_id"].astype(int)
        # 결측값/타입 정리: 이후 점수 계산 로직이 단순해진다.
        self.movies["title"] = self.movies["title"].fillna("")
        self.movies["overview"] = self.movies["overview"].fillna("")
        self.movies["genres"] = self.movies["genres"].fillna("")
        self.movies["primary_genre"] = self.movies.get("primary_genre", pd.Series(["unknown"] * len(self.movies))).fillna("unknown")
        self.movies["release_date"] = self.movies["release_date"].fillna("")
        self.movies["poster_url"] = self.movies["poster_url"].fillna("")
        self.movies["vote_average"] = (
            pd.to_numeric(self.movies["vote_average"], errors="coerce").fillna(0.0).astype(float)
        )

        with id_to_index_path.open("r", encoding="utf-8") as f:
            loaded_map = json.load(f)
        # JSON key가 문자열이므로 내부에서는 int 인덱스로 정규화한다.
        self.id_to_index = {str(k): int(v) for k, v in loaded_map.items()}

        self.movie_ids = self.movies["movie_id"].tolist()
        self.movie_id_to_index = {movie_id: idx for idx, movie_id in enumerate(self.movie_ids)}
        self.genre_tokens = [set(str(value).split()) for value in self.movies["genres"].tolist()]
        self.plot_keywords = [
            # 줄거리 설명용 키워드를 미리 뽑아두면 요청 시 계산량을 줄일 수 있다.
            self._extract_keywords(f"{title} {overview}")
            for title, overview in zip(self.movies["title"].tolist(), self.movies["overview"].tolist())
        ]

        content_idx_path = self.data_dir / "content_neighbor_indices.npy"
        content_score_path = self.data_dir / "content_neighbor_scores.npy"
        legacy_idx_path = self.data_dir / "neighbor_indices.npy"
        legacy_score_path = self.data_dir / "neighbor_scores.npy"

        if content_idx_path.exists() and content_score_path.exists():
            self.content_neighbor_indices = np.load(content_idx_path)
            self.content_neighbor_scores = np.load(content_score_path)
        elif legacy_idx_path.exists() and legacy_score_path.exists():
            self.content_neighbor_indices = np.load(legacy_idx_path)
            self.content_neighbor_scores = np.load(legacy_score_path)
        else:
            raise RecommenderLoadError(
                "Content neighbor artifacts are missing. "
                "Run backend/scripts/prepare_data.py first."
            )

        expected_rows = len(self.movies)
        if len(self.content_neighbor_indices) != expected_rows:
            raise RecommenderLoadError("Artifact mismatch: movies and content neighbor arrays differ.")

        self.cf_neighbor_indices = self._load_optional_array(
            self.data_dir / "cf_neighbor_indices.npy",
            (expected_rows, self.content_neighbor_indices.shape[1]),
            fill_value=-1,
            dtype=np.int32,
        )
        self.cf_neighbor_scores = self._load_optional_array(
            self.data_dir / "cf_neighbor_scores.npy",
            (expected_rows, self.content_neighbor_scores.shape[1]),
            fill_value=0.0,
            dtype=np.float32,
        )

        self.behavior_features = self._load_behavior_features(expected_rows)
        self.interactions = self._load_interactions()
        self.runtime_events_path = self.data_dir / "runtime_events.jsonl"
        self._runtime_events = self._load_runtime_events()
        self.movie_watch_users = self._build_movie_watch_users()

        popularity = self.behavior_features["behavior_score"].to_numpy(dtype=float)
        quality = (self.movies["vote_average"].to_numpy(dtype=float) / 10.0).clip(0.0, 1.0)
        popularity_rank_score = 0.7 * popularity + 0.3 * quality
        self.popular_indices = np.argsort(-popularity_rank_score)

    def _load_optional_array(
        self,
        path: Path,
        shape: tuple[int, int],
        fill_value: int | float,
        dtype,
    ) -> np.ndarray:
        # 옵션 아티팩트가 없거나 shape가 안 맞으면 기본 행렬로 안전하게 대체한다.
        if path.exists():
            loaded = np.load(path)
            if loaded.shape == shape:
                return loaded.astype(dtype)
        return np.full(shape, fill_value, dtype=dtype)

    def _load_behavior_features(self, movie_count: int) -> pd.DataFrame:
        # 행동 기반 피처 CSV를 읽고 기본값과 병합해 누락을 보정한다.
        path = self.data_dir / "behavior_features.csv"
        default = pd.DataFrame(
            {
                "movie_id": self.movie_ids,
                "total_interactions": [0] * movie_count,
                "popularity_score": [0.0] * movie_count,
                "completion_rate": [0.0] * movie_count,
                "like_rate": [0.0] * movie_count,
                "recent_trend": [0.0] * movie_count,
                "rating_signal": [0.0] * movie_count,
                "behavior_score": [0.0] * movie_count,
            }
        )
        if not path.exists():
            return default

        loaded = pd.read_csv(path)
        loaded["movie_id"] = pd.to_numeric(loaded["movie_id"], errors="coerce")
        loaded = loaded.dropna(subset=["movie_id"]).copy()
        loaded["movie_id"] = loaded["movie_id"].astype(int)

        merged = default.merge(loaded, on="movie_id", how="left", suffixes=("", "_loaded"))

        for column in [
            "total_interactions",
            "popularity_score",
            "completion_rate",
            "like_rate",
            "recent_trend",
            "rating_signal",
            "behavior_score",
        ]:
            loaded_column = f"{column}_loaded"
            if loaded_column in merged.columns:
                merged[column] = pd.to_numeric(merged[loaded_column], errors="coerce").fillna(merged[column])
                merged = merged.drop(columns=[loaded_column])

        return merged

    def _load_interactions(self) -> pd.DataFrame:
        # 사용자 상호작용 이력을 정규화한다.
        # 타입/결측을 정리해 추천 계산에서 예외를 줄인다.
        path = self.data_dir / "interactions.csv"
        if not path.exists():
            return pd.DataFrame(
                columns=[
                    "user_id",
                    "movie_id",
                    "implicit_score",
                    "liked",
                    "completion_ratio",
                    "device",
                    "locale",
                    "timestamp",
                ]
            )

        interactions = pd.read_csv(path)
        interactions["movie_id"] = pd.to_numeric(interactions.get("movie_id"), errors="coerce")
        interactions = interactions.dropna(subset=["movie_id"]).copy()
        interactions["movie_id"] = interactions["movie_id"].astype(int)

        interactions["user_id"] = interactions.get("user_id", "anonymous").fillna("anonymous").astype(str)
        interactions["implicit_score"] = (
            pd.to_numeric(interactions.get("implicit_score"), errors="coerce").fillna(0.0).clip(0.0, 1.0)
        )
        interactions["liked"] = (
            pd.to_numeric(interactions.get("liked"), errors="coerce").fillna(0).astype(int).clip(0, 1)
        )
        interactions["completion_ratio"] = (
            pd.to_numeric(interactions.get("completion_ratio"), errors="coerce").fillna(0.0).clip(0.0, 1.0)
        )
        interactions["device"] = interactions.get("device", "web").fillna("web").astype(str)
        interactions["locale"] = interactions.get("locale", "ko-KR").fillna("ko-KR").astype(str)

        timestamp_series = pd.to_datetime(interactions.get("timestamp"), errors="coerce", utc=True)
        fallback_now = datetime.now(timezone.utc).replace(tzinfo=None)
        interactions["timestamp"] = timestamp_series.dt.tz_convert(None).fillna(fallback_now)

        return interactions

    def _load_runtime_events(self) -> list[dict]:
        # 서버 실행 중 수집된 JSONL 이벤트를 메모리로 복원한다.
        if not self.runtime_events_path.exists():
            return []

        events: list[dict] = []
        with self.runtime_events_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return events

    def _extract_keywords(self, text: str, limit: int = 18) -> list[str]:
        # 간단한 토큰화 기반 키워드 추출.
        # 형태소 분석기 없이도 "왜 추천됐는지" 설명 근거를 만들기 위한 경량 로직.
        tokens = re.findall(r"[a-z0-9가-힣]+", str(text).lower())
        keywords: list[str] = []
        seen: set[str] = set()
        for token in tokens:
            if len(token) < 2:
                continue
            if token in PLOT_STOPWORDS:
                continue
            if token in seen:
                continue
            seen.add(token)
            keywords.append(token)
            if len(keywords) >= limit:
                break
        return keywords

    def _build_movie_watch_users(self) -> dict[int, set[str]]:
        # 각 영화를 본 사용자 집합을 만든다.
        # 협업 신호(함께 본 사용자 수) 계산에 사용된다.
        mapping: dict[int, set[str]] = defaultdict(set)
        for movie_id in self.movie_ids:
            mapping[int(movie_id)] = set()

        for row in self.interactions.itertuples(index=False):
            movie_id = int(getattr(row, "movie_id"))
            user_id = str(getattr(row, "user_id", "anonymous"))
            if movie_id in mapping and user_id:
                mapping[movie_id].add(user_id)

        for event in self._runtime_events:
            event_type = str(event.get("event_type", ""))
            if event_type not in {"select", "click", "watch", "like"}:
                continue
            movie_id = int(event.get("movie_id", 0))
            user_id = str(event.get("user_id", ""))
            if movie_id in mapping and user_id:
                mapping[movie_id].add(user_id)

        return mapping

    def _clip_score(self, value: float) -> float:
        # 점수를 0~1로 강제해 모델의 모든 신호 스케일을 맞춘다.
        return float(max(0.0, min(1.0, value)))

    def _weights_for_variant(self, variant: str) -> dict[str, float]:
        # A/B 변형에 따라 피처 가중치를 다르게 적용한다.
        if variant == "B":
            return {
                "content": 0.2,
                "collaborative": 0.3,
                "behavior": 0.2,
                "context": 0.1,
                "personalization": 0.15,
                "quality": 0.05,
            }
        return {
            "content": 0.28,
            "collaborative": 0.24,
            "behavior": 0.18,
            "context": 0.12,
            "personalization": 0.12,
            "quality": 0.06,
        }

    def assign_variant(self, user_id: str | None) -> str:
        # 사용자 ID를 해시해 A/B를 안정적으로 나눈다.
        # 같은 user_id는 항상 같은 variant를 받는다.
        if not user_id:
            return "A"
        digest = hashlib.md5(user_id.encode("utf-8")).hexdigest()
        return "A" if int(digest, 16) % 2 == 0 else "B"

    def _parse_neighbor_scores(self, indices: np.ndarray, scores: np.ndarray, source_idx: int) -> dict[int, float]:
        # np.ndarray 이웃 정보를 {candidate_idx: similarity} dict로 변환.
        mapping: dict[int, float] = {}
        for neighbor_idx, score in zip(indices[source_idx], scores[source_idx]):
            idx = int(neighbor_idx)
            if idx < 0 or idx >= len(self.movies):
                continue
            mapping[idx] = float(score)
        return mapping

    def _build_user_profile(self, user_id: str | None) -> UserProfile:
        # 사용자 이력(interactions + runtime events)에서
        # "본 영화 집합"과 "장르 선호 가중치"를 계산한다.
        if not user_id:
            return UserProfile(seen_movie_ids=set(), genre_preferences={})

        genre_pref: dict[str, float] = {}
        seen_movie_ids: set[int] = set()

        history = self.interactions[self.interactions["user_id"] == str(user_id)]
        for row in history.itertuples(index=False):
            movie_id = int(row.movie_id)
            seen_movie_ids.add(movie_id)
            idx = self.movie_id_to_index.get(movie_id)
            if idx is None:
                continue
            weight = float(getattr(row, "implicit_score", 0.0))
            for genre in self.genre_tokens[idx]:
                genre_pref[genre] = genre_pref.get(genre, 0.0) + weight

        event_weights = {
            "select": 0.5,
            "click": 0.4,
            "watch": 0.8,
            "like": 1.0,
        }

        for event in self._runtime_events:
            if str(event.get("user_id")) != str(user_id):
                continue
            event_type = str(event.get("event_type", ""))
            movie_id = int(event.get("movie_id", 0))
            if movie_id <= 0:
                continue
            if event_type in {"select", "click", "watch", "like"}:
                seen_movie_ids.add(movie_id)
            weight = event_weights.get(event_type, 0.0)
            idx = self.movie_id_to_index.get(movie_id)
            if idx is None or weight <= 0.0:
                continue
            for genre in self.genre_tokens[idx]:
                genre_pref[genre] = genre_pref.get(genre, 0.0) + weight

        return UserProfile(seen_movie_ids=seen_movie_ids, genre_preferences=genre_pref)

    def _personalization_score(self, candidate_idx: int, profile: UserProfile) -> float:
        # 후보 영화 장르와 사용자 장르 선호의 겹침 정도를 0~1로 점수화.
        if not profile.genre_preferences:
            return 0.0
        candidate_genres = self.genre_tokens[candidate_idx]
        if not candidate_genres:
            return 0.0

        matched = sum(profile.genre_preferences.get(genre, 0.0) for genre in candidate_genres)
        total = sum(profile.genre_preferences.values())
        if total <= 0:
            return 0.0
        return self._clip_score(matched / total)

    def _context_score(self, candidate_idx: int, ctx: RecommendationContext) -> float:
        # 시간대/디바이스/로케일 조건에 따라 컨텍스트 가산점을 준다.
        score = 0.45
        primary = str(self.movies.iloc[candidate_idx].primary_genre).lower()
        title = str(self.movies.iloc[candidate_idx].title)

        if 6 <= ctx.hour_of_day <= 11 and primary in {"animation", "family", "comedy"}:
            score += 0.18
        if 18 <= ctx.hour_of_day <= 23 and primary in {"action", "adventure", "thriller"}:
            score += 0.16
        if 0 <= ctx.hour_of_day <= 4 and primary in {"thriller", "crime", "mystery", "horror"}:
            score += 0.16

        if ctx.device == "mobile" and primary in {"comedy", "animation", "adventure"}:
            score += 0.08
        if ctx.device == "tv" and primary in {"action", "drama", "science", "sciencefiction"}:
            score += 0.08

        locale_lower = ctx.locale.lower()
        if locale_lower.startswith("ko") and re.search(r"[가-힣]", title):
            score += 0.2
        elif locale_lower.startswith("en") and re.search(r"[a-zA-Z]", title):
            score += 0.08

        return self._clip_score(score)

    def _build_candidate_pool(self, source_idx: int, top_n: int) -> list[int]:
        # 콘텐츠 이웃 + 협업 이웃 + 인기 영화를 합쳐 후보군을 만든다.
        # 이후 하이브리드 점수로 재정렬한다.
        neighbor_limit = min(max(top_n * 5, 25), self.content_neighbor_indices.shape[1])

        candidate_order: list[int] = []
        seen: set[int] = {source_idx}

        sources = [
            self.content_neighbor_indices[source_idx][:neighbor_limit],
            self.cf_neighbor_indices[source_idx][:neighbor_limit],
            self.popular_indices[: max(top_n * 3, 20)],
        ]

        for source in sources:
            for value in source:
                idx = int(value)
                if idx < 0 or idx >= len(self.movies):
                    continue
                if idx in seen:
                    continue
                seen.add(idx)
                candidate_order.append(idx)

        return candidate_order

    def _rank_reason(self, scores: dict[str, float]) -> str:
        # 어떤 피처가 가장 크게 기여했는지 1개 라벨로 요약.
        key_map = {
            "content": "콘텐츠 유사도",
            "collaborative": "협업필터링",
            "behavior": "행동신호",
            "context": "컨텍스트",
            "personalization": "개인화",
            "quality": "품질 점수",
        }
        dominant = max(key_map.keys(), key=lambda key: scores.get(key, 0.0))
        return key_map[dominant]

    def _build_reason_details(
        self,
        source_idx: int,
        candidate_idx: int,
        feature_scores: dict[str, float],
    ) -> dict:
        # 프론트 "이유 상세" 패널에 쓰일 구조화된 근거를 생성한다.
        # (공통 장르/키워드, 함께 본 사용자, 상위 기여 요인 등)
        source_genres = {genre for genre in self.genre_tokens[source_idx] if genre}
        candidate_genres = {genre for genre in self.genre_tokens[candidate_idx] if genre}
        shared_genres = sorted(source_genres.intersection(candidate_genres))

        source_keywords = self.plot_keywords[source_idx]
        candidate_keyword_set = set(self.plot_keywords[candidate_idx])
        shared_plot_keywords = [keyword for keyword in source_keywords if keyword in candidate_keyword_set][:6]

        source_movie_id = int(self.movie_ids[source_idx])
        candidate_movie_id = int(self.movie_ids[candidate_idx])
        source_users = self.movie_watch_users.get(source_movie_id, set())
        candidate_users = self.movie_watch_users.get(candidate_movie_id, set())

        co_watch_users = len(source_users.intersection(candidate_users))
        co_watch_ratio = self._clip_score((co_watch_users / len(source_users)) if source_users else 0.0)

        factor_labels = {
            "content": "장르/줄거리 유사도",
            "collaborative": "함께 본 사용자 패턴",
            "behavior": "완주율/좋아요 같은 행동신호",
            "context": "접속 환경 컨텍스트",
            "personalization": "개인화 선호",
            "quality": "평점 기반 품질",
        }
        sorted_factors = sorted(feature_scores.items(), key=lambda item: item[1], reverse=True)
        dominant_factors = [
            f"{factor_labels[name]} {(score * 100):.1f}%"
            for name, score in sorted_factors
            if score > 0.0
        ][:3]

        return {
            "shared_genres": shared_genres,
            "shared_plot_keywords": shared_plot_keywords,
            "co_watch_users": co_watch_users,
            "co_watch_ratio": co_watch_ratio,
            "source_watch_users": len(source_users),
            "candidate_watch_users": len(candidate_users),
            "dominant_factors": dominant_factors,
        }

    def _build_explanation(
        self,
        feature_scores: dict[str, float],
        context_score: float,
        locale: str,
        device: str,
        reason_details: dict,
    ) -> str:
        # 사람이 읽을 문장 형태의 설명 문자열을 만든다.
        # 규칙 기반으로 근거 문장을 누적하고 마지막에 합친다.
        reasons: list[str] = []

        shared_genres = reason_details.get("shared_genres", [])
        if shared_genres:
            joined = ", ".join(shared_genres[:3])
            reasons.append(f"장르가 겹칩니다 ({joined}).")

        shared_keywords = reason_details.get("shared_plot_keywords", [])
        if shared_keywords:
            keyword_joined = ", ".join(shared_keywords[:4])
            reasons.append(f"줄거리 키워드가 유사합니다 ({keyword_joined}).")

        co_watch_users = int(reason_details.get("co_watch_users", 0))
        source_watch_users = int(reason_details.get("source_watch_users", 0))
        if co_watch_users > 0 and source_watch_users > 0:
            ratio_percent = (co_watch_users / source_watch_users) * 100
            reasons.append(
                f"기준 영화를 본 사용자 {source_watch_users}명 중 {co_watch_users}명이 함께 시청했습니다 ({ratio_percent:.1f}%)."
            )

        if feature_scores["behavior"] >= 0.6:
            reasons.append("완주율·좋아요·최근 시청량이 높은 영화입니다.")
        if feature_scores["personalization"] >= 0.2:
            reasons.append("사용자 선호 장르 패턴과 잘 맞습니다.")
        if context_score >= 0.62:
            reasons.append(f"현재 환경({device}/{locale})에서 선호되는 경향이 반영됐습니다.")
        if feature_scores["quality"] >= 0.75:
            reasons.append("평점 기반 품질 점수가 높습니다.")

        if not reasons:
            reasons.append("하이브리드 점수가 종합적으로 높아 추천되었습니다.")

        return " ".join(reasons)

    def _rerank_diversity(
        self,
        scored_items: list[dict],
        top_n: int,
        seen_movie_ids: set[int],
    ) -> list[dict]:
        # 1차 점수 순위를 그대로 쓰지 않고 재정렬한다:
        # - 이미 본 영화는 감점
        # - 같은 장르가 과도하게 몰리면 감점
        selected: list[dict] = []
        genre_counts: dict[str, int] = {}
        remaining = scored_items.copy()

        while remaining and len(selected) < top_n:
            best_idx = -1
            best_adjusted = -1.0

            for idx, candidate in enumerate(remaining):
                movie_id = int(candidate["movie_id"])
                primary = str(candidate.get("primary_genre", "unknown"))

                seen_penalty = 0.25 if movie_id in seen_movie_ids else 0.0
                diversity_penalty = 0.08 * genre_counts.get(primary, 0)
                adjusted = float(candidate["similarity"]) - seen_penalty - diversity_penalty

                if adjusted > best_adjusted:
                    best_adjusted = adjusted
                    best_idx = idx

            if best_idx < 0:
                break

            chosen = remaining.pop(best_idx)
            chosen["similarity"] = self._clip_score(best_adjusted)
            primary = str(chosen.get("primary_genre", "unknown"))
            genre_counts[primary] = genre_counts.get(primary, 0) + 1
            selected.append(chosen)

        return selected

    def get_movie(self, movie_id: int) -> dict:
        # 단일 영화 조회(기준 영화 표시용)
        idx = self.id_to_index.get(str(movie_id))
        if idx is None:
            raise KeyError(movie_id)
        row = self.movies.iloc[idx]
        return {
            "movie_id": int(row.movie_id),
            "title": str(row.title),
            "vote_average": float(row.vote_average),
            "release_date": str(row.release_date),
            "poster_url": str(row.poster_url),
        }

    def search_movies(self, query: str, limit: int) -> list[dict]:
        # 제목 부분검색(대소문자 무시, 정규식 미사용)으로 안전하게 처리.
        mask = self.movies["title"].str.contains(query, case=False, na=False, regex=False)
        result_df = self.movies.loc[
            mask,
            ["movie_id", "title", "vote_average", "release_date", "poster_url"],
        ].head(limit)

        records = []
        for row in result_df.itertuples(index=False):
            records.append(
                {
                    "movie_id": int(row.movie_id),
                    "title": str(row.title),
                    "vote_average": float(row.vote_average),
                    "release_date": str(row.release_date),
                    "poster_url": str(row.poster_url),
                }
            )
        return records

    def recommend(
        self,
        movie_id: int,
        top_n: int,
        user_id: str | None,
        device: str,
        locale: str,
        hour_of_day: int | None,
        seen_movie_ids: set[int] | None,
    ) -> tuple[list[dict], dict]:
        # 메인 추천 파이프라인:
        # 1) 컨텍스트/프로필 준비
        # 2) 후보군 생성
        # 3) 6개 피처 점수 계산
        # 4) 가중합 + 설명 생성
        # 5) 다양성 재정렬
        source_idx = self.id_to_index.get(str(movie_id))
        if source_idx is None:
            raise KeyError(movie_id)

        variant = self.assign_variant(user_id)
        ctx = RecommendationContext(
            user_id=user_id,
            device=(device or "web").lower(),
            locale=locale or "ko-KR",
            hour_of_day=hour_of_day if hour_of_day is not None else datetime.now().hour,
            seen_movie_ids=seen_movie_ids or set(),
            variant=variant,
        )

        user_profile = self._build_user_profile(user_id)
        combined_seen = set(user_profile.seen_movie_ids) | set(ctx.seen_movie_ids)

        content_map = self._parse_neighbor_scores(self.content_neighbor_indices, self.content_neighbor_scores, source_idx)
        collaborative_map = self._parse_neighbor_scores(self.cf_neighbor_indices, self.cf_neighbor_scores, source_idx)

        candidate_pool = self._build_candidate_pool(source_idx, top_n)
        weights = self._weights_for_variant(variant)

        scored_items: list[dict] = []
        for candidate_idx in candidate_pool:
            row = self.movies.iloc[candidate_idx]
            movie_id_value = int(row.movie_id)

            behavior_row = self.behavior_features[self.behavior_features["movie_id"] == movie_id_value]
            if behavior_row.empty:
                behavior_score = 0.0
            else:
                behavior_score = float(behavior_row.iloc[0].behavior_score)

            content_score = self._clip_score(content_map.get(candidate_idx, 0.0))
            collaborative_score = self._clip_score(collaborative_map.get(candidate_idx, 0.0))
            personalization_score = self._personalization_score(candidate_idx, user_profile)
            context_score = self._context_score(candidate_idx, ctx)
            quality_score = self._clip_score(float(row.vote_average) / 10.0)

            # 각 피처 점수를 variant 가중치로 합쳐 최종 점수를 만든다.
            final_score = self._clip_score(
                weights["content"] * content_score
                + weights["collaborative"] * collaborative_score
                + weights["behavior"] * behavior_score
                + weights["context"] * context_score
                + weights["personalization"] * personalization_score
                + weights["quality"] * quality_score
            )

            feature_scores = {
                "content": content_score,
                "collaborative": collaborative_score,
                "behavior": behavior_score,
                "context": context_score,
                "personalization": personalization_score,
                "quality": quality_score,
            }
            reason_details = self._build_reason_details(
                source_idx=source_idx,
                candidate_idx=candidate_idx,
                feature_scores=feature_scores,
            )
            explanation = self._build_explanation(
                feature_scores=feature_scores,
                context_score=context_score,
                locale=ctx.locale,
                device=ctx.device,
                reason_details=reason_details,
            )

            scored_items.append(
                {
                    "movie_id": movie_id_value,
                    "title": str(row.title),
                    "vote_average": float(row.vote_average),
                    "release_date": str(row.release_date),
                    "poster_url": str(row.poster_url),
                    "similarity": final_score,
                    "primary_genre": str(row.primary_genre),
                    "score_breakdown": {
                        **feature_scores,
                        "final_score": final_score,
                    },
                    "rank_reason": self._rank_reason(feature_scores),
                    "explanation": explanation,
                    "reason_details": reason_details,
                }
            )

        # 1차 정렬 후, 중복/편향 완화를 위한 재랭킹 적용.
        scored_items.sort(key=lambda item: item["similarity"], reverse=True)
        reranked = self._rerank_diversity(scored_items, top_n, combined_seen)

        recommendations = []
        for item in reranked:
            item.pop("primary_genre", None)
            recommendations.append(item)

        meta = {
            "model_name": self.model_name,
            "model_version": self.model_version,
            "experiment_variant": variant,
            "candidate_count": len(candidate_pool),
            "served_at": datetime.now(timezone.utc).isoformat(),
        }

        return recommendations, meta

    def record_event(
        self,
        event_type: str,
        user_id: str,
        movie_id: int,
        variant: str | None,
        device: str,
        locale: str,
        watch_ratio: float | None,
        metadata: dict,
    ) -> None:
        # 사용자 행동 이벤트를 메모리+파일(JSONL)에 기록한다.
        # 이후 개인화/협업 신호로 재활용 가능하다.
        if movie_id not in self.movie_id_to_index:
            raise KeyError(movie_id)

        resolved_variant = variant or self.assign_variant(user_id)
        event = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event_type": event_type,
            "user_id": str(user_id),
            "movie_id": int(movie_id),
            "variant": str(resolved_variant),
            "device": str(device or "web"),
            "locale": str(locale or "ko-KR"),
            "watch_ratio": float(watch_ratio) if watch_ratio is not None else None,
            "metadata": metadata or {},
        }

        with self._event_lock:
            self._runtime_events.append(event)
            if event_type in {"select", "click", "watch", "like"}:
                if movie_id in self.movie_watch_users:
                    self.movie_watch_users[movie_id].add(str(user_id))
                else:
                    self.movie_watch_users[movie_id] = {str(user_id)}
            self.runtime_events_path.parent.mkdir(parents=True, exist_ok=True)
            with self.runtime_events_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(event, ensure_ascii=False) + "\n")

    def get_metrics(self) -> dict:
        # 운영 모니터링용 간단 지표(CTR/variant별 카운트) 집계.
        events = list(self._runtime_events)
        total_events = len(events)

        impressions = sum(1 for event in events if event.get("event_type") == "impression")
        clicks = sum(1 for event in events if event.get("event_type") == "click")
        watches = sum(1 for event in events if event.get("event_type") == "watch")
        likes = sum(1 for event in events if event.get("event_type") == "like")

        by_variant: dict[str, dict] = {}
        for event in events:
            variant = str(event.get("variant") or "A")
            if variant not in by_variant:
                by_variant[variant] = {
                    "impressions": 0,
                    "clicks": 0,
                    "watches": 0,
                    "likes": 0,
                    "ctr": 0.0,
                }

            event_type = event.get("event_type")
            if event_type == "impression":
                by_variant[variant]["impressions"] += 1
            elif event_type == "click":
                by_variant[variant]["clicks"] += 1
            elif event_type == "watch":
                by_variant[variant]["watches"] += 1
            elif event_type == "like":
                by_variant[variant]["likes"] += 1

        for variant_data in by_variant.values():
            impressions_count = variant_data["impressions"]
            variant_data["ctr"] = round(
                (variant_data["clicks"] / impressions_count) if impressions_count else 0.0,
                4,
            )

        return {
            "total_events": total_events,
            "impressions": impressions,
            "clicks": clicks,
            "watches": watches,
            "likes": likes,
            "ctr": round((clicks / impressions) if impressions else 0.0, 4),
            "by_variant": by_variant,
        }
