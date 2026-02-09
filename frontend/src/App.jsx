import { useEffect, useMemo, useState } from "react";
import axios from "axios";

// 환경변수로 백엔드 주소를 바꿀 수 있고, 없으면 로컬 기본값을 사용한다.
const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";

// "현재 사용 환경(모바일/웹)"을 판별해서 추천 API에 컨텍스트로 보낸다.
function getDeviceType() {
  const ua = navigator.userAgent || "";
  if (/Mobi|Android|iPhone|iPad/i.test(ua)) {
    return "mobile";
  }
  return "web";
}

function App() {
  // useState: "값을 기억"하고, set함수를 호출하면 자동으로 다시 렌더링된다.
  const [query, setQuery] = useState("");
  const [searchResults, setSearchResults] = useState([]);
  const [selectedMovie, setSelectedMovie] = useState(null);
  const [recommendations, setRecommendations] = useState([]);
  const [focusedRecommendation, setFocusedRecommendation] = useState(null);
  const [topN, setTopN] = useState(10);
  const [loading, setLoading] = useState(false);
  const [searching, setSearching] = useState(false);
  const [error, setError] = useState("");
  const [variant, setVariant] = useState("-");
  const [candidateCount, setCandidateCount] = useState(0);
  const [userId, setUserId] = useState(() => localStorage.getItem("movie-user-id") || "demo-user-001");
  const [seenMovieIds, setSeenMovieIds] = useState([]);
  const [brokenPosters, setBrokenPosters] = useState({});

  const locale = navigator.language || "ko-KR";
  const device = getDeviceType();

  // useEffect(..., [userId]): userId가 바뀔 때만 실행된다.
  // 입력한 사용자 ID를 localStorage에 저장해 새로고침 후에도 유지한다.
  useEffect(() => {
    localStorage.setItem("movie-user-id", userId);
  }, [userId]);

  // useMemo: axios 클라이언트를 매 렌더링마다 새로 만들지 않고 재사용한다.
  const client = useMemo(
    () =>
      axios.create({
        baseURL: API_BASE_URL,
        timeout: 4000,
      }),
    []
  );

  // 공통 이벤트 전송 함수.
  // "클릭/노출/선택" 같은 행동 데이터를 백엔드에 기록해 협업/행동 신호에 활용한다.
  const trackEvent = async (eventType, movieId, extra = {}) => {
    if (!movieId || !userId.trim()) {
      return;
    }

    try {
      await client.post("/events", {
        event_type: eventType,
        user_id: userId.trim(),
        movie_id: movieId,
        variant: variant === "-" ? null : variant,
        device,
        locale,
        ...extra,
      });
    } catch {
      // Event logging failure should not break UI.
    }
  };

  // 폼 submit 이벤트 핸들러.
  // e.preventDefault()로 브라우저 기본 새로고침을 막고 JS로 API 호출을 진행한다.
  const onSearch = async (event) => {
    event.preventDefault();
    if (!query.trim()) {
      setSearchResults([]);
      return;
    }

    setSearching(true);
    setError("");
    try {
      const response = await client.get("/movies/search", {
        params: { q: query, limit: 12 },
      });
      setSearchResults(response.data.results || []);
    } catch (searchError) {
      const detail = searchError?.response?.data?.detail;
      setError(detail ? `영화 검색 실패: ${detail}` : "영화 검색에 실패했습니다. API 서버 상태를 확인하세요.");
    } finally {
      setSearching(false);
    }
  };

  // 선택된 영화 ID를 기준으로 추천 목록을 가져오는 핵심 함수.
  const fetchRecommendations = async (movieId) => {
    setLoading(true);
    setError("");

    try {
      const response = await client.get("/recommend", {
        params: {
          movie_id: movieId,
          top_n: topN,
          user_id: userId.trim() || undefined,
          device,
          locale,
          seen_movie_ids: seenMovieIds.join(","),
        },
      });

      const source = response.data.source;
      const recs = response.data.recommendations || [];
      const meta = response.data.meta || {};

      setSelectedMovie(source);
      setRecommendations(recs);
      // "이유 상세" 패널의 기본값은 첫 번째 추천 영화로 맞춘다.
      setFocusedRecommendation(recs[0] || null);
      setVariant(meta.experiment_variant || "-");
      setCandidateCount(meta.candidate_count || 0);
      // 함수형 업데이트: 이전 state(prev)를 안전하게 받아 중복 없이 누적한다.
      setSeenMovieIds((prev) => Array.from(new Set([...prev, source.movie_id])));

      // 추천 카드가 화면에 보였다는 노출(impression) 이벤트를 기록한다.
      recs.forEach((movie) => {
        trackEvent("impression", movie.movie_id);
      });
    } catch (recommendError) {
      const detail = recommendError?.response?.data?.detail;
      setError(detail ? `추천 실패: ${detail}` : "추천 결과를 불러오지 못했습니다.");
    } finally {
      setLoading(false);
    }
  };

  // 하나의 클릭 동작에서:
  // 1) 이벤트를 기록하고 2) 같은 영화를 기준으로 다시 추천을 갱신한다.
  const onMovieClick = async (movie, clickType = "select") => {
    await trackEvent(clickType, movie.movie_id);
    await fetchRecommendations(movie.movie_id);
  };

  return (
    <main className="min-h-screen bg-ink font-body text-fog">
      <div className="pointer-events-none absolute inset-0 overflow-hidden">
        <div className="absolute -left-20 -top-20 h-80 w-80 rounded-full bg-emerald-300/20 blur-3xl" />
        <div className="absolute -right-10 top-32 h-72 w-72 rounded-full bg-orange-300/20 blur-3xl" />
      </div>

      <div className="relative mx-auto flex w-full max-w-6xl flex-col gap-8 px-4 py-10 md:px-8">
        <header className="rounded-3xl border border-white/15 bg-white/5 p-6 shadow-card backdrop-blur-sm">
          <p className="text-sm uppercase tracking-[0.28em] text-mint">Movie Recommendation Service</p>
          <h1 className="mt-2 font-display text-4xl md:text-5xl">Movie Match Hybrid</h1>
          <p className="mt-3 max-w-3xl text-sm text-fog/80 md:text-base">
            콘텐츠 + 협업 + 행동 + 컨텍스트 + 랭킹 + 재정렬 + A/B 실험을 결합한 하이브리드 추천입니다.
          </p>

          <div className="mt-4 grid gap-3 md:grid-cols-4">
            <div className="rounded-xl border border-white/15 bg-black/20 p-3">
              <p className="text-[11px] uppercase tracking-[0.15em] text-fog/65">User ID</p>
              <input
                value={userId}
                onChange={(event) => setUserId(event.target.value)}
                className="mt-1 w-full rounded-lg border border-white/20 bg-black/20 px-2 py-1 text-sm outline-none focus:border-mint"
              />
            </div>
            <div className="rounded-xl border border-white/15 bg-black/20 p-3">
              <p className="text-[11px] uppercase tracking-[0.15em] text-fog/65">Experiment</p>
              <p className="mt-1 text-lg font-semibold text-ember">Variant {variant}</p>
            </div>
            <div className="rounded-xl border border-white/15 bg-black/20 p-3">
              <p className="text-[11px] uppercase tracking-[0.15em] text-fog/65">Device</p>
              <p className="mt-1 text-sm">{device}</p>
            </div>
            <div className="rounded-xl border border-white/15 bg-black/20 p-3">
              <p className="text-[11px] uppercase tracking-[0.15em] text-fog/65">Candidate Pool</p>
              <p className="mt-1 text-sm">{candidateCount}</p>
            </div>
          </div>
        </header>

        <section className="grid gap-6 lg:grid-cols-[360px,1fr]">
          <aside className="rounded-3xl border border-white/15 bg-white/5 p-5 shadow-card backdrop-blur-sm">
            {/* 좌측: 사용자 입력 영역 (검색어, 추천 개수 슬라이더) */}
            <form className="space-y-3" onSubmit={onSearch}>
              <label className="text-xs uppercase tracking-[0.2em] text-fog/70" htmlFor="movie-search">
                영화 검색
              </label>
              <div className="flex gap-2">
                <input
                  id="movie-search"
                  value={query}
                  onChange={(event) => setQuery(event.target.value)}
                  placeholder="예: Toy Story"
                  className="w-full rounded-xl border border-white/20 bg-black/20 px-3 py-2 text-sm text-fog outline-none transition focus:border-mint"
                />
                <button
                  type="submit"
                  className="rounded-xl bg-mint px-4 py-2 text-sm font-semibold text-ink transition hover:bg-emerald-200"
                >
                  {searching ? "검색중" : "검색"}
                </button>
              </div>

              <label className="block text-xs uppercase tracking-[0.2em] text-fog/70" htmlFor="topn">
                추천 개수: {topN}
              </label>
              <input
                id="topn"
                type="range"
                min="3"
                max="20"
                value={topN}
                onChange={(event) => setTopN(Number(event.target.value))}
                className="h-2 w-full cursor-pointer accent-ember"
              />
            </form>

            <ul className="mt-4 max-h-[420px] space-y-2 overflow-y-auto pr-1">
              {/* 조건부 렌더링: 검색 결과가 없으면 안내 문구 표시 */}
              {searchResults.length === 0 && (
                <li className="rounded-xl border border-dashed border-white/20 px-3 py-4 text-sm text-fog/65">
                  검색 후 영화를 선택하세요.
                </li>
              )}
              {/* 반복 렌더링: searchResults 배열을 map으로 UI 카드로 변환 */}
              {searchResults.map((movie) => (
                <li key={movie.movie_id}>
                  <button
                    type="button"
                    onClick={() => onMovieClick(movie, "select")}
                    className="w-full rounded-xl border border-white/10 bg-black/20 px-3 py-3 text-left transition hover:border-mint/60"
                  >
                    <p className="font-semibold">{movie.title}</p>
                    <p className="text-xs text-fog/70">
                      ID {movie.movie_id} · 평점 {movie.vote_average.toFixed(1)}
                    </p>
                  </button>
                </li>
              ))}
            </ul>
          </aside>

          <section className="rounded-3xl border border-white/15 bg-white/5 p-5 shadow-card backdrop-blur-sm">
            {/* 에러가 있을 때만 표시하는 조건부 렌더링 */}
            {error && <p className="mb-4 rounded-xl bg-red-500/20 px-3 py-2 text-sm text-red-100">{error}</p>}

            {!selectedMovie && (
              <div className="rounded-2xl border border-dashed border-white/20 px-6 py-14 text-center text-fog/70">
                좌측 검색 결과에서 영화를 선택하면 추천 목록이 표시됩니다.
              </div>
            )}

            {selectedMovie && (
              <>
                <div className="mb-5 rounded-2xl border border-white/15 bg-black/20 p-4">
                  <p className="text-xs uppercase tracking-[0.2em] text-mint">Selected Movie</p>
                  <h2 className="mt-1 text-2xl font-semibold">{selectedMovie.title}</h2>
                  <p className="text-sm text-fog/75">
                    ID {selectedMovie.movie_id} · 평점 {selectedMovie.vote_average.toFixed(1)} · {selectedMovie.release_date || "날짜 없음"}
                  </p>
                </div>

                {!loading && focusedRecommendation && (
                  /* 추천 이유를 한눈에 확인하는 요약 패널 */
                  <div className="mb-5 rounded-2xl border border-emerald-200/25 bg-emerald-200/10 p-4">
                    <p className="text-xs uppercase tracking-[0.2em] text-emerald-100">Why Recommended</p>
                    <h3 className="mt-1 text-lg font-semibold">{focusedRecommendation.title}</h3>
                    <p className="mt-2 text-sm text-fog/90">{focusedRecommendation.explanation}</p>
                    <div className="mt-3 grid gap-2 text-xs text-fog/80 md:grid-cols-2">
                      <p>
                        공통 장르:{" "}
                        {(focusedRecommendation.reason_details?.shared_genres || []).slice(0, 4).join(", ") || "근거 없음"}
                      </p>
                      <p>
                        줄거리 키워드:{" "}
                        {(focusedRecommendation.reason_details?.shared_plot_keywords || []).slice(0, 5).join(", ") || "근거 없음"}
                      </p>
                      <p>
                        함께 본 사용자: {focusedRecommendation.reason_details?.co_watch_users || 0}명 / 기준 영화 시청자{" "}
                        {focusedRecommendation.reason_details?.source_watch_users || 0}명
                      </p>
                      <p>
                        주요 요인:{" "}
                        {(focusedRecommendation.reason_details?.dominant_factors || []).slice(0, 2).join(" · ") || "근거 없음"}
                      </p>
                    </div>
                  </div>
                )}

                {loading && <p className="text-sm text-fog/70">추천 결과를 불러오는 중입니다...</p>}

                {!loading && (
                  <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
                    {recommendations.map((movie) => {
                      // API의 score_breakdown 객체가 없을 가능성을 대비한 안전 처리.
                      const breakdown = movie.score_breakdown || {};
                      // 포스터 URL이 없거나 이미지 로드 실패 시 "포스터 없음" 대체 UI로 전환.
                      const isBroken = brokenPosters[movie.movie_id] || !movie.poster_url;

                      return (
                        <article
                          key={`${selectedMovie.movie_id}-${movie.movie_id}`}
                          className="overflow-hidden rounded-2xl border border-white/10 bg-black/20"
                        >
                          {isBroken ? (
                            <div className="flex h-52 items-center justify-center bg-white/5 text-sm text-fog/60">
                              포스터 없음
                            </div>
                          ) : (
                            <img
                              src={movie.poster_url}
                              alt={`${movie.title} poster`}
                              className="h-52 w-full object-cover"
                              loading="lazy"
                              onError={() =>
                                // 이미지 로드 실패한 movie_id를 state에 기록해 재시도 루프를 막는다.
                                setBrokenPosters((prev) => ({
                                  ...prev,
                                  [movie.movie_id]: true,
                                }))
                              }
                            />
                          )}

                          <div className="space-y-1 p-3">
                            <h3 className="line-clamp-2 font-semibold">{movie.title}</h3>
                            <p className="text-xs text-fog/75">
                              ID {movie.movie_id} · 평점 {movie.vote_average.toFixed(1)}
                            </p>
                            <p className="text-xs text-ember">최종점수 {(movie.similarity * 100).toFixed(1)}%</p>
                            <p className="text-[11px] text-fog/65">주요근거: {movie.rank_reason}</p>
                            <p className="line-clamp-2 text-[11px] text-fog/70">{movie.explanation}</p>
                            <p className="text-[11px] text-fog/60">
                              C{((breakdown.content || 0) * 100).toFixed(0)} / CF{((breakdown.collaborative || 0) * 100).toFixed(0)} /
                              B{((breakdown.behavior || 0) * 100).toFixed(0)} / P{((breakdown.personalization || 0) * 100).toFixed(0)}
                            </p>

                            <div className="mt-2 grid grid-cols-2 gap-2">
                              <button
                                type="button"
                                // 상세 이유 패널의 기준 영화만 바꾸고 추천 목록 자체는 유지.
                                onClick={() => setFocusedRecommendation(movie)}
                                className="rounded-lg border border-emerald-300/40 px-2 py-1 text-xs text-emerald-100 transition hover:border-emerald-200"
                              >
                                이유 상세
                              </button>
                              <button
                                type="button"
                                // 해당 영화를 새로운 기준 영화(source)로 재추천.
                                onClick={() => onMovieClick(movie, "click")}
                                className="rounded-lg border border-white/20 px-2 py-1 text-xs transition hover:border-mint hover:text-mint"
                              >
                                이 영화 기준
                              </button>
                            </div>
                          </div>
                        </article>
                      );
                    })}
                  </div>
                )}
              </>
            )}
          </section>
        </section>
      </div>
    </main>
  );
}

export default App;
