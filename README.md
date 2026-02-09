# 뮤비데이터셋 기반 하이브리드 영화 추천 서비스

`FastAPI + React + Docker` 기반의 영화 추천 서비스입니다. 단순 콘텐츠 유사도에서 확장해 실제 서비스 패턴에 맞춘 **7요소 하이브리드 추천**을 구현했습니다.

## 1. 하이브리드 추천 7요소

1. 콘텐츠 기반 유사도 (TF-IDF + Cosine)
2. 협업 필터링 (유저-아이템 상호작용 기반)
3. 행동 신호 (인기/완주율/좋아요/최근 트렌드)
4. 컨텍스트 반영 (device/locale/hour)
5. 랭킹 모델 (가중 결합 점수)
6. 재정렬 (다양성, 이미 본 영화 패널티)
7. A/B 실험 (user_id 기반 Variant A/B)

## 2. 프로젝트 구조

```text
.
├── backend
│   ├── app
│   │   ├── main.py
│   │   ├── config.py
│   │   ├── schemas.py
│   │   └── services/recommender.py
│   ├── scripts/fetch_tmdb_movies.py
│   ├── scripts/refresh_from_tmdb.py
│   ├── scripts/prepare_data.py
│   ├── tests/test_api.py
│   ├── requirements.txt
│   └── Dockerfile
├── frontend
│   ├── src/App.jsx
│   ├── src/main.jsx
│   ├── src/index.css
│   ├── package.json
│   ├── Dockerfile
│   └── nginx.conf
├── data
│   ├── raw/movies_metadata.csv
│   └── processed
└── docker-compose.yml
```

## 3. 데이터 전처리

프로젝트 루트에서 실행:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
python backend/scripts/prepare_data.py \
  --input data/raw/movies_metadata.csv \
  --interactions data/raw/user_interactions.csv \
  --output-dir data/processed \
  --neighbors 20
```

`--interactions` 파일이 없으면 샘플 사용자 행동 로그를 자동 생성합니다.

### 3-1. TMDB API로 원본 데이터 수집

TMDB API 키 발급 후 환경변수 설정:

```bash
export TMDB_API_KEY=YOUR_TMDB_API_KEY
```

수집만 실행:

```bash
python backend/scripts/fetch_tmdb_movies.py \
  --output data/raw/movies_metadata.csv \
  --language ko-KR \
  --region KR \
  --pages 30
```

수집 + 전처리 자동 실행(권장):

```bash
python backend/scripts/refresh_from_tmdb.py \
  --language ko-KR \
  --region KR \
  --pages 30 \
  --processed-output-dir data/processed
```

한국 영화 + 해외 영화를 최대한 많이 모으는 대량 수집 예시:

```bash
python backend/scripts/refresh_from_tmdb.py \
  --language ko-KR \
  --regions KR,US,JP,GB,FR,DE,IN \
  --sort-bys popularity.desc,vote_count.desc,primary_release_date.desc \
  --original-languages ko,en,ja,fr,de,es,it,zh,hi \
  --include-unfiltered \
  --min-vote-count 0 \
  --pages 200 \
  --max-records 50000 \
  --processed-output-dir data/processed
```

참고:

- TMDB discover는 쿼리 1개당 최대 500페이지 제한이 있습니다.
- 여러 `region/sort/original_language` 조합으로 돌린 뒤 `id` 기준 중복 제거해 데이터 수를 늘립니다.

생성 아티팩트:

- `data/processed/movies.csv`
- `data/processed/id_to_index.json`
- `data/processed/content_neighbor_indices.npy`
- `data/processed/content_neighbor_scores.npy`
- `data/processed/cf_neighbor_indices.npy`
- `data/processed/cf_neighbor_scores.npy`
- `data/processed/behavior_features.csv`
- `data/processed/interactions.csv`
- `data/processed/tfidf_vectorizer.joblib`
- `data/processed/artifact_meta.json`

## 4. 백엔드 실행

```bash
source .venv/bin/activate
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000
```

Swagger: `http://localhost:8000/docs`

### API

1. `GET /health`

2. `GET /movies/search?q=toy&limit=10`

3. `GET /recommend`

Query params:

- `movie_id` (필수)
- `user_id` (선택)
- `device` (`web`/`mobile`/`tv`)
- `locale` (예: `ko-KR`)
- `hour_of_day` (0~23)
- `seen_movie_ids` (콤마 구분)
- `top_n`

응답에는 `score_breakdown`(content/collaborative/behavior/context/personalization/quality/final), `rank_reason`, `explanation`, `reason_details`(공통 장르/줄거리 키워드/함께 본 사용자 수), `experiment_variant`가 포함됩니다.

4. `POST /events`

추천 노출/클릭/시청/좋아요 이벤트 추적

5. `GET /metrics`

A/B variant별 CTR 등 지표 확인

## 5. 프론트엔드 실행

```bash
cd frontend
npm install
cp .env.example .env
npm run dev
```

기본 접속: `http://localhost:5173`

`.env`:

```bash
VITE_API_BASE_URL=http://localhost:8000
```

## 6. Docker 실행

프로젝트 루트에서:

```bash
python backend/scripts/prepare_data.py --input data/raw/movies_metadata.csv --output-dir data/processed
docker compose up --build
```

접속 주소:

- Backend API: `http://localhost:8000`
- Swagger: `http://localhost:8000/docs`
- Frontend UI: `http://localhost:5173`

## 7. 테스트

```bash
python -m pytest backend/tests -q
```

## 8. 운영 팁

- 추천 응답 속도는 사전 계산 아티팩트 조회 구조로 유지됩니다.
- 상호작용 로그를 누적할수록 협업/행동/개인화 신호가 개선됩니다.
- A/B 지표는 `/metrics`로 관찰하고 가중치를 조정하면 됩니다.

## 9. Windows 실행 가이드 (집에서 그대로 실행)

권장 환경:

- Python 3.12+
- Node.js 18+
- Git
- Docker Desktop

### 9-1. 저장소 클론

```powershell
git clone <YOUR_REPO_URL>
cd movie
```

### 9-2. 백엔드 실행 (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
python backend\scripts\prepare_data.py --input data\raw\movies_metadata.csv --output-dir data\processed
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000
```

`Activate.ps1` 실행 권한 오류가 나면 PowerShell을 관리자 권한으로 열고:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Swagger: `http://localhost:8000/docs`

### 9-3. 프론트엔드 실행 (새 PowerShell 창)

```powershell
cd frontend
npm install
Copy-Item .env.example .env
npm run dev
```

브라우저: `http://localhost:5173`

`.env` 기본값:

```env
VITE_API_BASE_URL=http://localhost:8000
```

### 9-4. Docker로 한 번에 실행

프로젝트 루트에서:

```powershell
docker compose up --build
```

접속:

- Backend: `http://localhost:8000`
- Frontend: `http://localhost:5173`

## 10. Git 업로드 절차

이 프로젝트 폴더 기준으로 최초 1회:

```bash
cd /Users/apple/Desktop/movie
git init
git branch -M main
git add .
git commit -m "feat: hybrid movie recommender with tmdb refresh and docs"
git remote add origin <YOUR_REPO_URL>
git push -u origin main
```

이미 원격이 있으면:

```bash
git add .
git commit -m "docs: update windows run guide"
git push
```
