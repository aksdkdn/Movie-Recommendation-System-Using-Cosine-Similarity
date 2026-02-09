from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import httpx
import pandas as pd

TMDB_BASE_URL = "https://api.themoviedb.org/3"
OUTPUT_COLUMNS = [
    "id",
    "title",
    "overview",
    "genres",
    "vote_average",
    "release_date",
    "poster_path",
]


def parse_csv_list(value: str | None) -> list[str]:
    # "KR,US,JP" 같은 문자열을 ["KR","US","JP"]로 변환.
    if not value:
        return []
    parsed: list[str] = []
    for token in value.split(","):
        token = token.strip()
        if token:
            parsed.append(token)
    return parsed


def parse_args() -> argparse.Namespace:
    # 수집 범위를 세밀하게 제어할 수 있도록 CLI 옵션을 모두 명시한다.
    parser = argparse.ArgumentParser(description="Fetch movie metadata from TMDB API")
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="TMDB API key. If omitted, TMDB_API_KEY env var is used.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/raw/movies_metadata.csv"),
        help="Output CSV path",
    )
    parser.add_argument(
        "--language",
        type=str,
        default="ko-KR",
        help="TMDB language, e.g. ko-KR or en-US",
    )
    parser.add_argument(
        "--region",
        type=str,
        default="KR",
        help="Single region code (used when --regions is not set)",
    )
    parser.add_argument(
        "--regions",
        type=str,
        default=None,
        help="Comma-separated regions for wide crawl, e.g. KR,US,JP,GB,FR,DE,IN",
    )
    parser.add_argument(
        "--pages",
        type=int,
        default=20,
        help="Number of discover pages to fetch (1 page ~= 20 movies)",
    )
    parser.add_argument(
        "--sort-by",
        type=str,
        default="popularity.desc",
        help="Single sort key (used when --sort-bys is not set)",
    )
    parser.add_argument(
        "--sort-bys",
        type=str,
        default=None,
        help="Comma-separated sort keys, e.g. popularity.desc,vote_count.desc,primary_release_date.desc",
    )
    parser.add_argument(
        "--min-vote-count",
        type=int,
        default=30,
        help="Minimum vote_count filter",
    )
    parser.add_argument(
        "--include-adult",
        action="store_true",
        help="Include adult movies",
    )
    parser.add_argument(
        "--with-original-language",
        type=str,
        default=None,
        help="Optional single original language filter, e.g. ko",
    )
    parser.add_argument(
        "--original-languages",
        type=str,
        default=None,
        help="Comma-separated original language filters for wide crawl, e.g. ko,en,ja,fr,de",
    )
    parser.add_argument(
        "--include-unfiltered",
        action="store_true",
        help="When original language filters are used, also include queries without this filter",
    )
    parser.add_argument(
        "--max-records",
        type=int,
        default=0,
        help="Stop after collecting this many unique movies (0 = no limit)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=15.0,
        help="Request timeout seconds",
    )
    parser.add_argument(
        "--retry",
        type=int,
        default=3,
        help="Max retries per request",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=0.08,
        help="Delay between page calls in seconds",
    )
    return parser.parse_args()


def resolve_api_key(cli_key: str | None) -> str:
    # 인자값 우선, 없으면 환경변수 fallback.
    api_key = cli_key or os.getenv("TMDB_API_KEY")
    if not api_key:
        raise ValueError("TMDB API key is required. Use --api-key or set TMDB_API_KEY.")
    return api_key


def fetch_json_with_retry(
    client: httpx.Client,
    endpoint: str,
    params: dict,
    max_retry: int,
) -> dict:
    # 네트워크/일시 오류를 고려한 재시도 래퍼.
    # 실패 원인을 상세 메시지로 남겨 디버깅을 쉽게 한다.
    last_error: Exception | None = None
    for attempt in range(1, max_retry + 1):
        try:
            response = client.get(endpoint, params=params)
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as exc:
            status_code = exc.response.status_code
            response_text = exc.response.text.strip().replace("\n", " ")
            preview = response_text[:400] if response_text else "(empty response)"
            last_error = RuntimeError(
                f"TMDB request failed ({status_code}) for {endpoint}. "
                f"Response: {preview}"
            )
        except httpx.RequestError as exc:
            last_error = RuntimeError(
                f"TMDB network error for {endpoint}: {exc!s}"
            )
        except Exception as exc:  # noqa: BLE001
            last_error = exc

        if attempt < max_retry:
            time.sleep(0.5 * attempt)

    assert last_error is not None
    raise last_error


def fetch_genre_map(client: httpx.Client, base_params: dict, max_retry: int) -> dict[int, str]:
    # genre_id -> genre_name 사전 생성.
    payload = fetch_json_with_retry(
        client=client,
        endpoint=f"{TMDB_BASE_URL}/genre/movie/list",
        params=base_params,
        max_retry=max_retry,
    )
    genres = payload.get("genres", [])
    mapping: dict[int, str] = {}
    for genre in genres:
        genre_id = genre.get("id")
        name = genre.get("name")
        if isinstance(genre_id, int) and isinstance(name, str) and name:
            mapping[genre_id] = name
    return mapping


def build_movie_record(movie: dict, genre_map: dict[int, str]) -> dict:
    # TMDB 응답 1건을 우리 CSV 스키마에 맞게 정규화한다.
    genre_ids = movie.get("genre_ids") or []
    genre_list: list[dict[str, object]] = []
    for genre_id in genre_ids:
        if not isinstance(genre_id, int):
            continue
        genre_name = genre_map.get(genre_id)
        if genre_name:
            genre_list.append({"id": genre_id, "name": genre_name})

    movie_id = movie.get("id")
    title = movie.get("title") or movie.get("name") or ""
    overview = movie.get("overview") or ""
    vote_average = movie.get("vote_average") or 0.0
    release_date = movie.get("release_date") or ""
    poster_path = movie.get("poster_path") or ""

    return {
        "id": int(movie_id) if isinstance(movie_id, int) else 0,
        "title": str(title),
        "overview": str(overview),
        "genres": json.dumps(genre_list, ensure_ascii=False),
        "vote_average": float(vote_average),
        "release_date": str(release_date),
        "poster_path": str(poster_path),
    }


def fetch_movies(args: argparse.Namespace, api_key: str) -> pd.DataFrame:
    # 실제 수집 루프:
    # region x sort x original_language x page 조합으로 discover 호출.
    client = httpx.Client(timeout=args.timeout)
    try:
        base_params = {"api_key": api_key, "language": args.language}
        genre_map = fetch_genre_map(client=client, base_params=base_params, max_retry=args.retry)

        records: list[dict] = []
        seen_ids: set[int] = set()
        max_pages = max(1, min(int(args.pages), 500))
        max_records = max(0, int(args.max_records))

        regions = parse_csv_list(args.regions) or [args.region]
        sort_bys = parse_csv_list(args.sort_bys) or [args.sort_by]

        original_languages = parse_csv_list(args.original_languages)
        if not original_languages and args.with_original_language:
            original_languages = [args.with_original_language]

        language_filters: list[str | None]
        if original_languages:
            language_filters = original_languages.copy()
            if args.include_unfiltered:
                # 언어 필터 없는 쿼리도 함께 돌려 전체 풀을 넓힌다.
                language_filters = [None, *language_filters]
        else:
            language_filters = [None]

        for region in regions:
            for sort_by in sort_bys:
                for original_language in language_filters:
                    query_label = f"region={region}, sort={sort_by}, original_language={original_language or 'ALL'}"
                    print(f"Fetching: {query_label}")

                    for page in range(1, max_pages + 1):
                        params = {
                            **base_params,
                            "region": region,
                            "sort_by": sort_by,
                            "include_adult": str(args.include_adult).lower(),
                            "vote_count.gte": args.min_vote_count,
                            "page": page,
                        }
                        if original_language:
                            params["with_original_language"] = original_language

                        payload = fetch_json_with_retry(
                            client=client,
                            endpoint=f"{TMDB_BASE_URL}/discover/movie",
                            params=params,
                            max_retry=args.retry,
                        )
                        results = payload.get("results", [])
                        if not results:
                            break

                        before_count = len(records)
                        for movie in results:
                            record = build_movie_record(movie, genre_map)
                            movie_id = int(record["id"])
                            # 중복 movie_id는 한 번만 채택.
                            if movie_id <= 0 or movie_id in seen_ids:
                                continue
                            seen_ids.add(movie_id)
                            records.append(record)

                        added = len(records) - before_count
                        if added == 0 and page >= 3:
                            # Stop early when this query stops yielding new ids.
                            break

                        if max_records > 0 and len(records) >= max_records:
                            frame = pd.DataFrame.from_records(records, columns=OUTPUT_COLUMNS)
                            frame = frame.drop_duplicates(subset=["id"]).reset_index(drop=True)
                            return frame

                        time.sleep(args.sleep)

        if not records:
            raise RuntimeError("No movies fetched from TMDB. Check query filters or API key.")

        frame = pd.DataFrame.from_records(records, columns=OUTPUT_COLUMNS)
        frame = frame.drop_duplicates(subset=["id"]).reset_index(drop=True)
        return frame
    finally:
        # 예외가 나도 HTTP 연결 리소스는 정리한다.
        client.close()


def save_movies(df: pd.DataFrame, output_path: Path) -> None:
    # 출력 폴더가 없으면 먼저 생성하고 CSV로 저장.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8")


def main() -> None:
    args = parse_args()
    api_key = resolve_api_key(args.api_key)

    movies_df = fetch_movies(args, api_key)
    save_movies(movies_df, args.output)

    print(f"Fetched {len(movies_df)} movies from TMDB")
    print(f"Saved to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
