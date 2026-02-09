from __future__ import annotations

from fastapi import Body, Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware

from .config import Settings, load_settings
from .schemas import (
    EventRequest,
    EventResponse,
    MetricsResponse,
    RecommendResponse,
    SearchResponse,
)
from .services.recommender import MovieRecommender, RecommenderLoadError


def create_app(settings: Settings | None = None) -> FastAPI:
    # FastAPI 앱 팩토리 패턴:
    # 테스트/운영에서 설정을 주입하기 쉽다.
    app = FastAPI(
        title="Movie Recommendation API",
        description="7요소 하이브리드 영화 추천 API (콘텐츠+협업+행동+컨텍스트+A/B)",
        version="2.0.0",
    )

    app_settings = settings or load_settings()

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.on_event("startup")
    async def startup_event() -> None:
        # 서버 시작 시 1회 실행:
        # 추천에 필요한 아티팩트(csv/npy/json)를 메모리에 로드한다.
        app.state.recommender = MovieRecommender(app_settings.data_dir)

    def get_recommender(request: Request) -> MovieRecommender:
        # Depends에서 재사용할 의존성 함수.
        # 준비 전 요청은 503으로 명확히 응답한다.
        recommender = getattr(request.app.state, "recommender", None)
        if recommender is None:
            raise HTTPException(status_code=503, detail="Recommender is not ready")
        return recommender

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/movies/search", response_model=SearchResponse)
    async def search_movies(
        q: str = Query(..., min_length=1, description="검색할 영화 제목"),
        limit: int = Query(10, ge=1, le=app_settings.max_search_results),
        recommender: MovieRecommender = Depends(get_recommender),
    ) -> SearchResponse:
        # Query 파라미터 검증(min_length/ge/le)은 FastAPI가 자동 수행한다.
        results = recommender.search_movies(q, limit)
        return SearchResponse(results=results)

    @app.get("/recommend", response_model=RecommendResponse)
    async def recommend(
        movie_id: int = Query(..., gt=0, description="기준 영화 ID"),
        user_id: str | None = Query(default=None, description="사용자 ID (A/B 및 개인화에 사용)"),
        device: str = Query(default="web", description="접속 디바이스: web/mobile/tv"),
        locale: str = Query(default="ko-KR", description="언어/국가 코드"),
        hour_of_day: int | None = Query(default=None, ge=0, le=23, description="0~23 시각"),
        seen_movie_ids: str | None = Query(
            default=None,
            description="이미 본 영화 ID 목록(콤마 구분, 예: 1,2,3)",
        ),
        top_n: int = Query(
            app_settings.default_top_n,
            ge=1,
            le=app_settings.max_top_n,
            description="반환할 추천 영화 수",
        ),
        recommender: MovieRecommender = Depends(get_recommender),
    ) -> RecommendResponse:
        # "1,2,3" 형태 문자열을 set[int]로 파싱해 중복을 제거한다.
        parsed_seen: set[int] = set()
        if seen_movie_ids:
            for token in seen_movie_ids.split(","):
                token = token.strip()
                if not token:
                    continue
                if token.isdigit():
                    parsed_seen.add(int(token))

        try:
            source = recommender.get_movie(movie_id)
            recommendations, meta = recommender.recommend(
                movie_id=movie_id,
                top_n=top_n,
                user_id=user_id,
                device=device,
                locale=locale,
                hour_of_day=hour_of_day,
                seen_movie_ids=parsed_seen,
            )
        except KeyError as exc:
            # 예외를 HTTP 상태코드로 변환해 프론트가 처리하기 쉽게 만든다.
            raise HTTPException(status_code=404, detail=f"Movie ID not found: {movie_id}") from exc
        except RecommenderLoadError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        return RecommendResponse(source=source, recommendations=recommendations, meta=meta)

    @app.post("/events", response_model=EventResponse)
    async def track_event(
        payload: EventRequest = Body(...),
        recommender: MovieRecommender = Depends(get_recommender),
    ) -> EventResponse:
        # Body(...): JSON 요청 본문을 EventRequest 스키마로 검증한다.
        try:
            recommender.record_event(
                event_type=payload.event_type,
                user_id=payload.user_id,
                movie_id=payload.movie_id,
                variant=payload.variant,
                device=payload.device,
                locale=payload.locale,
                watch_ratio=payload.watch_ratio,
                metadata=payload.metadata,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"Movie ID not found: {payload.movie_id}") from exc
        return EventResponse(accepted=True, message="event recorded")

    @app.get("/metrics", response_model=MetricsResponse)
    async def metrics(recommender: MovieRecommender = Depends(get_recommender)) -> MetricsResponse:
        payload = recommender.get_metrics()
        return MetricsResponse(**payload)

    return app


app = create_app()
