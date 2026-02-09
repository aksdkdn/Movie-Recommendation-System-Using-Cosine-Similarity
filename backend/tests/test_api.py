from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.config import Settings
from app.main import create_app


def build_test_artifacts(base_dir: Path) -> None:
    base_dir.mkdir(parents=True, exist_ok=True)

    movies = pd.DataFrame(
        [
            {
                "movie_id": 1,
                "title": "Toy Story",
                "overview": "A story about toys coming alive.",
                "genres": "animation family",
                "primary_genre": "animation",
                "vote_average": 7.7,
                "release_date": "1995-10-30",
                "poster_url": "https://example.com/toy.jpg",
            },
            {
                "movie_id": 2,
                "title": "Toy Story 2",
                "overview": "Toys reunite for another adventure.",
                "genres": "animation family",
                "primary_genre": "animation",
                "vote_average": 7.6,
                "release_date": "1999-10-30",
                "poster_url": "https://example.com/toy2.jpg",
            },
            {
                "movie_id": 3,
                "title": "The Matrix",
                "overview": "A hacker discovers reality is a simulation.",
                "genres": "action sci fi",
                "primary_genre": "action",
                "vote_average": 8.2,
                "release_date": "1999-03-31",
                "poster_url": "https://example.com/matrix.jpg",
            },
        ]
    )
    movies.to_csv(base_dir / "movies.csv", index=False)

    with (base_dir / "id_to_index.json").open("w", encoding="utf-8") as f:
        json.dump({"1": 0, "2": 1, "3": 2}, f)

    content_indices = np.array([[1, 2], [0, 2], [0, 1]], dtype=np.int32)
    content_scores = np.array([[0.95, 0.2], [0.95, 0.15], [0.2, 0.15]], dtype=np.float32)
    cf_indices = np.array([[1, 2], [0, 2], [1, 0]], dtype=np.int32)
    cf_scores = np.array([[0.85, 0.1], [0.85, 0.12], [0.22, 0.2]], dtype=np.float32)

    np.save(base_dir / "neighbor_indices.npy", content_indices)
    np.save(base_dir / "neighbor_scores.npy", content_scores)
    np.save(base_dir / "content_neighbor_indices.npy", content_indices)
    np.save(base_dir / "content_neighbor_scores.npy", content_scores)
    np.save(base_dir / "cf_neighbor_indices.npy", cf_indices)
    np.save(base_dir / "cf_neighbor_scores.npy", cf_scores)

    behavior_features = pd.DataFrame(
        [
            {
                "movie_id": 1,
                "total_interactions": 100,
                "popularity_score": 1.0,
                "completion_rate": 0.8,
                "like_rate": 0.7,
                "recent_trend": 0.7,
                "rating_signal": 0.78,
                "behavior_score": 0.82,
            },
            {
                "movie_id": 2,
                "total_interactions": 75,
                "popularity_score": 0.75,
                "completion_rate": 0.82,
                "like_rate": 0.74,
                "recent_trend": 0.6,
                "rating_signal": 0.76,
                "behavior_score": 0.78,
            },
            {
                "movie_id": 3,
                "total_interactions": 60,
                "popularity_score": 0.6,
                "completion_rate": 0.79,
                "like_rate": 0.8,
                "recent_trend": 0.55,
                "rating_signal": 0.82,
                "behavior_score": 0.75,
            },
        ]
    )
    behavior_features.to_csv(base_dir / "behavior_features.csv", index=False)

    interactions = pd.DataFrame(
        [
            {
                "user_id": "demo-user",
                "movie_id": 1,
                "rating": 4.5,
                "completion_ratio": 1.0,
                "liked": 1,
                "timestamp": "2025-01-01T12:00:00",
                "device": "web",
                "locale": "ko-KR",
                "implicit_score": 0.95,
            },
            {
                "user_id": "demo-user",
                "movie_id": 2,
                "rating": 4.3,
                "completion_ratio": 0.9,
                "liked": 1,
                "timestamp": "2025-01-02T12:00:00",
                "device": "web",
                "locale": "ko-KR",
                "implicit_score": 0.89,
            },
            {
                "user_id": "other-user",
                "movie_id": 3,
                "rating": 4.8,
                "completion_ratio": 0.95,
                "liked": 1,
                "timestamp": "2025-01-03T12:00:00",
                "device": "mobile",
                "locale": "en-US",
                "implicit_score": 0.93,
            },
        ]
    )
    interactions.to_csv(base_dir / "interactions.csv", index=False)


def test_recommend_api_hybrid(tmp_path: Path) -> None:
    data_dir = tmp_path / "processed"
    build_test_artifacts(data_dir)

    settings = Settings(data_dir=data_dir, max_search_results=20, default_top_n=10, max_top_n=20)
    app = create_app(settings)

    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json() == {"status": "ok"}

        search_resp = client.get("/movies/search", params={"q": "Toy", "limit": 5})
        assert search_resp.status_code == 200
        assert len(search_resp.json()["results"]) == 2

        rec_resp = client.get(
            "/recommend",
            params={
                "movie_id": 1,
                "top_n": 2,
                "user_id": "demo-user",
                "device": "web",
                "locale": "ko-KR",
            },
        )
        assert rec_resp.status_code == 200
        payload = rec_resp.json()
        assert payload["source"]["movie_id"] == 1
        assert len(payload["recommendations"]) == 2
        assert payload["meta"]["experiment_variant"] in {"A", "B"}
        assert "score_breakdown" in payload["recommendations"][0]
        assert payload["recommendations"][0]["explanation"]
        assert "reason_details" in payload["recommendations"][0]
        assert "shared_genres" in payload["recommendations"][0]["reason_details"]
        assert payload["recommendations"][0]["movie_id"] == 2

        track_resp = client.post(
            "/events",
            json={
                "event_type": "impression",
                "user_id": "demo-user",
                "movie_id": 2,
                "variant": payload["meta"]["experiment_variant"],
                "device": "web",
                "locale": "ko-KR",
            },
        )
        assert track_resp.status_code == 200

        click_resp = client.post(
            "/events",
            json={
                "event_type": "click",
                "user_id": "demo-user",
                "movie_id": 2,
                "variant": payload["meta"]["experiment_variant"],
                "device": "web",
                "locale": "ko-KR",
            },
        )
        assert click_resp.status_code == 200

        metrics_resp = client.get("/metrics")
        assert metrics_resp.status_code == 200
        metrics_payload = metrics_resp.json()
        assert metrics_payload["impressions"] == 1
        assert metrics_payload["clicks"] == 1
        assert metrics_payload["ctr"] == 1.0

        not_found_resp = client.get("/recommend", params={"movie_id": 999, "top_n": 2})
        assert not_found_resp.status_code == 404
