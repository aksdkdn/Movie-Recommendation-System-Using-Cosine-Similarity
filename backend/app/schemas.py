from __future__ import annotations

from typing import Any, Dict, List, Literal

from pydantic import BaseModel, Field


# Pydantic BaseModel:
# API 요청/응답 데이터의 "형식"과 "검증 규칙"을 함께 선언한다.
class MovieSummary(BaseModel):
    movie_id: int = Field(..., description="Movie ID")
    title: str = Field(..., description="Movie title")
    vote_average: float = Field(..., description="Average vote score")
    release_date: str = Field(default="", description="Release date")
    poster_url: str = Field(default="", description="Poster image URL")


class ScoreBreakdown(BaseModel):
    # 각 점수는 0~1 범위로 제한해 잘못된 값 유입을 막는다.
    content: float = Field(..., ge=0.0, le=1.0)
    collaborative: float = Field(..., ge=0.0, le=1.0)
    behavior: float = Field(..., ge=0.0, le=1.0)
    context: float = Field(..., ge=0.0, le=1.0)
    personalization: float = Field(..., ge=0.0, le=1.0)
    quality: float = Field(..., ge=0.0, le=1.0)
    final_score: float = Field(..., ge=0.0, le=1.0)


class ReasonDetails(BaseModel):
    shared_genres: List[str] = Field(default_factory=list)
    shared_plot_keywords: List[str] = Field(default_factory=list)
    co_watch_users: int = Field(default=0, ge=0)
    co_watch_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    source_watch_users: int = Field(default=0, ge=0)
    candidate_watch_users: int = Field(default=0, ge=0)
    dominant_factors: List[str] = Field(default_factory=list)


class RecommendedMovie(MovieSummary):
    # MovieSummary를 상속해 공통 필드를 재사용하고,
    # 추천 화면에 필요한 상세 필드만 추가한다.
    similarity: float = Field(..., ge=0.0, le=1.0, description="Final hybrid score")
    score_breakdown: ScoreBreakdown
    rank_reason: str = Field(default="", description="Primary reason for ranking")
    explanation: str = Field(default="", description="Human-readable recommendation reason")
    reason_details: ReasonDetails


class RecommendMeta(BaseModel):
    model_name: str
    model_version: str
    experiment_variant: str
    candidate_count: int
    served_at: str


class RecommendResponse(BaseModel):
    source: MovieSummary
    recommendations: List[RecommendedMovie]
    meta: RecommendMeta


class SearchResponse(BaseModel):
    results: List[MovieSummary]


class EventRequest(BaseModel):
    # Literal: 허용된 이벤트 타입만 들어오도록 강제한다.
    event_type: Literal["impression", "click", "watch", "like", "select", "search"]
    user_id: str = Field(..., min_length=1)
    movie_id: int = Field(..., gt=0)
    variant: str | None = None
    device: str = Field(default="web")
    locale: str = Field(default="ko-KR")
    watch_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class EventResponse(BaseModel):
    accepted: bool
    message: str


class VariantMetrics(BaseModel):
    impressions: int
    clicks: int
    watches: int
    likes: int
    ctr: float


class MetricsResponse(BaseModel):
    total_events: int
    impressions: int
    clicks: int
    watches: int
    likes: int
    ctr: float
    by_variant: Dict[str, VariantMetrics]
