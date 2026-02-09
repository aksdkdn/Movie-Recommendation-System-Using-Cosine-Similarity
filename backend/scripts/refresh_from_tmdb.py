from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    # CLI 인자 정의:
    # "수집(fetch) 단계" + "아티팩트 생성(prepare) 단계"에 필요한 옵션을 한 곳에서 받는다.
    parser = argparse.ArgumentParser(description="Fetch TMDB data then rebuild recommendation artifacts")
    parser.add_argument("--api-key", type=str, default=None, help="TMDB API key (fallback: TMDB_API_KEY env)")
    parser.add_argument("--language", type=str, default="ko-KR", help="TMDB language")
    parser.add_argument("--region", type=str, default="KR", help="TMDB region")
    parser.add_argument(
        "--regions",
        type=str,
        default=None,
        help="Comma-separated regions for wide crawl, e.g. KR,US,JP,GB,FR,DE,IN",
    )
    parser.add_argument("--pages", type=int, default=20, help="Number of TMDB discover pages")
    parser.add_argument("--sort-by", type=str, default="popularity.desc", help="Discover sort key")
    parser.add_argument(
        "--sort-bys",
        type=str,
        default=None,
        help="Comma-separated discover sort keys for wide crawl",
    )
    parser.add_argument("--min-vote-count", type=int, default=30, help="Minimum vote_count")
    parser.add_argument("--with-original-language", type=str, default=None, help="Optional original language filter")
    parser.add_argument(
        "--original-languages",
        type=str,
        default=None,
        help="Comma-separated original language filters, e.g. ko,en,ja,fr,de",
    )
    parser.add_argument(
        "--include-unfiltered",
        action="store_true",
        help="When original language filters are used, also include unfiltered crawl",
    )
    parser.add_argument(
        "--max-records",
        type=int,
        default=0,
        help="Stop fetch phase after collecting this many unique movies (0 = no limit)",
    )
    parser.add_argument("--include-adult", action="store_true", help="Include adult movies")

    parser.add_argument(
        "--raw-output",
        type=Path,
        default=Path("data/raw/movies_metadata.csv"),
        help="Fetched raw CSV output path",
    )
    parser.add_argument(
        "--interactions",
        type=Path,
        default=Path("data/raw/user_interactions.csv"),
        help="Optional interactions CSV path",
    )
    parser.add_argument(
        "--processed-output-dir",
        type=Path,
        default=Path("data/processed"),
        help="Processed artifact output directory",
    )
    parser.add_argument("--neighbors", type=int, default=20, help="Neighbor count for prepare step")
    parser.add_argument("--max-features", type=int, default=20000, help="TF-IDF max features")
    parser.add_argument("--seed", type=int, default=42, help="Synthetic interaction seed")
    return parser.parse_args()


def quote_cmd(parts: list[str]) -> str:
    # 로그 출력용 안전 문자열(쉘 인용 처리).
    return " ".join(shlex.quote(part) for part in parts)


def main() -> None:
    # 함수 단위로 흐름을 분리해
    # "입력 파싱 -> 검증 -> fetch 실행 -> prepare 실행" 구조를 명확히 유지한다.
    args = parse_args()

    scripts_dir = Path(__file__).resolve().parent
    fetch_script = scripts_dir / "fetch_tmdb_movies.py"
    prepare_script = scripts_dir / "prepare_data.py"

    if not fetch_script.exists() or not prepare_script.exists():
        raise FileNotFoundError("Required scripts are missing in backend/scripts")

    env = os.environ.copy()
    if args.api_key:
        # 명시적으로 넣은 키가 있으면 우선 적용.
        env["TMDB_API_KEY"] = args.api_key

    if not env.get("TMDB_API_KEY"):
        # 사전 검증으로 뒤늦은 API 실패를 줄인다.
        raise ValueError("TMDB API key is required. Use --api-key or TMDB_API_KEY env var.")

    fetch_cmd = [
        sys.executable,
        str(fetch_script),
        "--output",
        str(args.raw_output),
        "--language",
        args.language,
        "--region",
        args.region,
        "--pages",
        str(args.pages),
        "--sort-by",
        args.sort_by,
        "--min-vote-count",
        str(args.min_vote_count),
    ]
    if args.regions:
        fetch_cmd.extend(["--regions", args.regions])
    if args.sort_bys:
        fetch_cmd.extend(["--sort-bys", args.sort_bys])
    if args.with_original_language:
        fetch_cmd.extend(["--with-original-language", args.with_original_language])
    if args.original_languages:
        fetch_cmd.extend(["--original-languages", args.original_languages])
    if args.include_unfiltered:
        fetch_cmd.append("--include-unfiltered")
    if args.max_records > 0:
        fetch_cmd.extend(["--max-records", str(args.max_records)])
    if args.include_adult:
        fetch_cmd.append("--include-adult")

    prepare_cmd = [
        sys.executable,
        str(prepare_script),
        "--input",
        str(args.raw_output),
        "--interactions",
        str(args.interactions),
        "--output-dir",
        str(args.processed_output_dir),
        "--neighbors",
        str(args.neighbors),
        "--max-features",
        str(args.max_features),
        "--seed",
        str(args.seed),
    ]

    print("[1/2] Fetching TMDB movies")
    print(quote_cmd(fetch_cmd))
    # subprocess.run(check=True):
    # 하위 프로세스 실패 시 즉시 예외를 내서 다음 단계로 진행하지 않는다.
    subprocess.run(fetch_cmd, check=True, env=env)

    print("[2/2] Preparing recommendation artifacts")
    print(quote_cmd(prepare_cmd))
    subprocess.run(prepare_cmd, check=True, env=env)

    print("Done. API dataset refresh completed.")


if __name__ == "__main__":
    # python script.py로 직접 실행될 때만 main을 호출.
    main()
