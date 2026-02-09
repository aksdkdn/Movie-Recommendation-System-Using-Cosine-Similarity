from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "processed"


@dataclass(frozen=True)
class Settings:
    # dataclass를 사용해 "설정값 묶음"을 구조화한다.
    # frozen=True라서 런타임 중 실수로 값이 바뀌지 않는다.
    data_dir: Path
    max_search_results: int
    default_top_n: int
    max_top_n: int


def load_settings() -> Settings:
    # 환경변수 -> 기본값 순서로 읽는다.
    # 운영/개발 환경별로 코드를 바꾸지 않고 설정만 바꿀 수 있다.
    data_dir = Path(os.getenv("MOVIE_DATA_DIR", str(DEFAULT_DATA_DIR))).expanduser().resolve()
    max_search_results = int(os.getenv("MAX_SEARCH_RESULTS", "20"))
    default_top_n = int(os.getenv("DEFAULT_TOP_N", "10"))
    max_top_n = int(os.getenv("MAX_TOP_N", "20"))
    return Settings(
        data_dir=data_dir,
        max_search_results=max_search_results,
        default_top_n=default_top_n,
        max_top_n=max_top_n,
    )
