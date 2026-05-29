# rPPG Stress Web — Design Spec

- **Date**: 2026-05-29
- **Status**: Draft → Pending user review
- **Owner**: smchoi@clify.co.kr

## 1. Goal

웹 브라우저에서 카메라 영상으로 얼굴을 보고 **30초간 측정**해 **4개의 스트레스 지표**(RMSSD 기반 스코어, Baevsky SI, LF/HF, SNS/PNS 복합)를 산출·표시하는 데모 웹 애플리케이션. 두 가지 모드 제공:

- **실시간 모드** — 30초 측정 중 BVP 파형과 4개 지표를 라이브로 갱신
- **비디오 모드** — 30초 측정 후 결과 페이지에서 일괄 표시

`open-rppg`(Python/JAX)의 FacePhys 모델을 백엔드 추론 엔진으로 사용한다.

## 2. Non-goals

- 측정 이력 저장 / 추세 분석 / 사용자 인증
- 모바일 네이티브 앱 (PWA는 옵션 보류)
- 다중 동시 세션 / 다중 워커
- 의료기기 인증, 임상 검증
- 클라우드 배포 (로컬 실행만 정식 지원)

## 3. System Architecture

```
Browser (React + Vite + FSD + TypeScript)
  getUserMedia 30fps
    → MediaPipe Face Detection (Worker)
    → ROI crop ~128×128 → JPEG encode
    → WebSocket binary
  ◀── BVP samples + 4 stress metrics (1Hz JSON)
    → Live chart / Dashboard / Result page

WebSocket (ws://localhost:8000/ws/measure)

Server (FastAPI + uvicorn + open-rppg)
  Per-connection MeasurementSession
    - rppg.Model (FacePhys, 앱 시작 시 warm-up)
    - 30s BVP buffer (np.float32 × 900)
    - 1Hz analyzer tick
  Stress aggregator
    - heartpy + rppg.get_prv → RMSSD, SDNN, VLF/LF/HF
    - Baevsky SI (custom: Mo, AMo, MxDMn)
    - SNS/PNS composite (z-score 가중합)
  emit {bvp, hr, rmssd, baevsky, lfhf, sns, pns, sqi, progress, reliability}
```

핵심 책임 분리:

| 레이어 | 책임 |
|--------|-----|
| Browser | 카메라, 얼굴 검출, ROI 송신, 시각화. **신호 처리 없음** |
| WebSocket | 양방향. 업: ROI 프레임 / 다운: 1Hz 분석 결과 |
| Server | 추론, BVP 누적, HRV/Stress 계산, 세션 상태 유지 |

서버는 WebSocket 연결당 stateful 세션 1개를 유지한다.

## 4. Frontend (FSD)

### 4.1 Routing

| 경로 | 페이지 | 비고 |
|------|-------|-----|
| `/` | HomePage | 모드 선택 |
| `/realtime` | RealtimePage | 라이브 갱신 |
| `/video` | VideoCapturePage | 측정 중 진행률만 |
| `/video/result` | VideoResultPage | 세션 store에서 데이터 read; 없으면 `/video`로 리다이렉트 |

### 4.2 FSD 레이어 트리

```
frontend/src/
├── app/                  providers, router, styles
├── pages/                home, realtime-measure, video-measure, video-result
├── widgets/              camera-viewfinder, bvp-live-chart, stress-dashboard,
│                         progress-ring, connection-banner
├── features/
│   ├── face-detection/   MediaPipe 래퍼 (Web Worker), ROI emit, jpeg-encode
│   ├── measurement-session/   Zustand store, 상태 머신, 30s 타이머
│   ├── frame-streamer/   ROI → WS 송신, fps 스로틀
│   └── metrics-receiver/ WS 메시지 수신 → store dispatch
├── entities/
│   ├── measurement/      domain types, reliability lib
│   └── stress-metric/    MetricCard, ReliabilityBadge, thresholds.ts
└── shared/
    ├── api/              ws-client.ts, ws-protocol.ts (서버와 1:1)
    ├── ui/               Button, Card, Badge, Gauge
    ├── lib/              throttle, time
    └── config/           app-config (WS_URL, 30s, 30fps), stress-thresholds
```

레이어 의존성: `app → pages → widgets → features → entities → shared` 단방향. 횡단 import 금지.

### 4.3 상태 관리

Zustand 단일 store. 측정 1회분 데이터만 메모리 보유.

```typescript
type SessionState = {
  status: 'idle' | 'preparing' | 'measuring' | 'finalizing' | 'done' | 'error';
  mode: 'realtime' | 'video' | null;
  startedAt: number | null;
  progress: number;                  // 0..1
  bvpSamples: Float32Array;          // 최대 900 (30s × 30Hz)
  hr: number | null;
  metrics: {
    rmssd: MetricSnapshot | null;
    baevsky: MetricSnapshot | null;
    lfhf: MetricSnapshot | null;
    snsPns: MetricSnapshot | null;
  };
  sqi: number;                       // 0..1
  faceDetected: boolean;

  start(mode: 'realtime' | 'video'): void;
  pushBvp(samples: Float32Array): void;
  updateMetrics(payload: MetricsPayload): void;
  finish(): void;
  reset(): void;
};

type MetricSnapshot = {
  value: number | null;
  category?: string;                 // 지표별 카테고리 enum
  reliability: 'insufficient' | 'low' | 'medium' | 'high';
};
```

### 4.4 페이지별 위젯 구성

| 페이지 | 위젯 |
|--------|-----|
| RealtimePage | CameraViewfinder + ProgressRing + **BvpLiveChart** + **StressDashboard(mode='live')** + ConnectionBanner |
| VideoCapturePage | CameraViewfinder + ProgressRing + ConnectionBanner (지표 숨김) |
| VideoResultPage | 결과 헤더 + BvpChart(전구간) + StressDashboard(mode='final') + "다시 측정" |

### 4.5 카메라/MediaPipe 격리

`features/face-detection`은 Web Worker에서 MediaPipe Tasks Vision을 실행한다.
- Main thread: `<video>` 캡처, 화면 렌더
- Worker thread: OffscreenCanvas로 프레임 수신 → bbox/crop 산출 → ArrayBuffer postMessage
- Main thread: WS 송신

30fps에서 메인 스레드 프레임 드랍 방지가 목적.

## 5. Backend

### 5.1 디렉토리

```
backend/
├── pyproject.toml
├── app/
│   ├── main.py                FastAPI 앱, CORS, 라우터, 시작 시 모델 warm-up
│   ├── api/ws.py              WebSocket /ws/measure
│   ├── core/config.py         Settings (포트, 30s, 30fps, SQI 임계)
│   ├── core/logging.py
│   ├── session/manager.py     연결당 세션 생성·정리
│   ├── session/session.py     MeasurementSession (상태 머신)
│   ├── rppg/inference.py      InferenceEngine (open-rppg 래퍼)
│   ├── rppg/buffer.py         BvpBuffer (np.float32 × 900)
│   ├── stress/aggregator.py   4개 지표 일괄 산출 진입점
│   ├── stress/rmssd.py
│   ├── stress/baevsky.py      Mo/AMo/MxDMn 직접 구현
│   ├── stress/lfhf.py         rppg.get_prv 위임
│   ├── stress/sns_pns.py
│   ├── stress/reliability.py  경과시간/SQI → 등급
│   └── schemas/messages.py    Pydantic 메시지 (TS와 1:1)
└── tests/
    ├── test_stress_rmssd.py
    ├── test_stress_baevsky.py
    ├── test_stress_lfhf.py
    ├── test_stress_sns_pns.py
    ├── test_reliability.py
    ├── test_aggregator_null.py
    └── test_session_lifecycle.py
```

### 5.2 핵심 클래스

```python
class MeasurementSession:
    def __init__(self, mode: Literal['realtime', 'video']) -> None: ...
    async def push_frame(self, jpeg_bytes: bytes) -> None: ...
    async def tick(self) -> TickMessage: ...        # 매 1s
    async def finalize(self) -> FinalMessage: ...   # 30s 종료
    @property
    def elapsed(self) -> float: ...
    @property
    def progress(self) -> float: ...

class InferenceEngine:
    def __init__(self) -> None:
        self._model = rppg.Model()                  # FacePhys
        self._state = None                          # SSM state (세션 내 유지)
    def process_frame(self, rgb: np.ndarray) -> list[float]: ...
    def reset(self) -> None: ...
```

### 5.3 동시성

- `rppg.Model`은 앱 시작 시 1회 로드 + warm-up 추론 1회 (JAX JIT 컴파일 미리 트리거)
- 세션별로는 SSM state 분리
- 추론은 `loop.run_in_executor`로 스레드풀 위임 → 이벤트 루프 비차단
- 1Hz 분석 루프는 `asyncio.create_task`
- 데모 가정상 **단일 동시 세션만 허용**. 두 번째 클라이언트는 close 1013(`BUSY`)으로 거부

## 6. WebSocket Protocol

### 6.1 메시지 매트릭스

| 방향 | 형식 | 용도 |
|-----|------|-----|
| C→S | text JSON | 제어 (start, stop) |
| C→S | binary | JPEG 인코딩 ROI (~128×128) |
| S→C | text JSON | 상태/지표/에러 |

### 6.2 메시지 스키마

```jsonc
// C→S
{ "type": "start", "mode": "realtime" | "video", "fps": 30 }
{ "type": "stop" }
// binary → JPEG ROI

// S→C
{ "type": "ready", "fps": 30, "duration": 30.0 }

{
  "type": "tick",
  "t": 5.0,
  "progress": 0.167,
  "faceDetected": true,
  "sqi": 0.87,
  "hr": 72.3,
  "bvpDelta": [0.12, -0.34, /* 직전 1초 ~30샘플 */],
  "metrics": {
    "rmssd":   { "value": 42.1, "score": 65, "category": "normal", "reliability": "high" },
    "baevsky": { "value": 87.5, "category": "normal", "reliability": "low" },
    "lfhf":    { "value": 1.34, "category": "balanced", "reliability": "low" },
    "snsPns":  { "sns": 0.45, "pns": 0.62, "reliability": "low" }
  }
}

{
  "type": "final",
  "duration": 30.0,
  "hr": 72.3,
  "bvpFull": [/* 900샘플 */],
  "rrIntervals": [/* ms */],
  "sqiMean": 0.85,
  "metrics": { /* tick과 동일 구조, 전구간 기반 */ }
}

{ "type": "warn",  "code": "FACE_LOST" | "LOW_SQI" | "BAD_MESSAGE" | "ALREADY_STARTED" | "LOW_FPS", "message": "..." }
{ "type": "error", "code": "INFER_FAILED" | "INTERNAL", "message": "..." }
```

연결 거부:
- 이미 다른 세션이 진행 중일 때 새 클라이언트 접속 → **WS close 1013 (`BUSY`)**. 별도 메시지 송신 없이 클로즈만.

Enums:
- `reliability`: `"insufficient" | "low" | "medium" | "high"`
- Baevsky `category`: `"very_calm" | "normal" | "moderate" | "high" | "very_high"`
- RMSSD `category`: `"calm" | "normal" | "moderate" | "high"`
- LF/HF `category`: `"parasympathetic" | "balanced" | "sympathetic" | "highly_stressed"`

### 6.3 타이밍

```
WS open
 → "start" 수신 → 세션 생성, InferenceEngine 초기화
 → "ready" 송신
 → 30 fps 프레임 수신 (binary) → 추론 → BVP append (executor)
 → 1 Hz 타이머: aggregator.aggregate() → "tick" 송신
 → t == 30.0s: finalize() → "final" 송신 → WS close 1000
```

## 7. Signal Processing & Stress Metrics

### 7.1 파이프라인

```
JPEG ROI → cv2.imdecode → RGB 128×128
        → InferenceEngine.process_frame() → 0 또는 1 BVP 샘플
        → BvpBuffer.push()
        → (1Hz) preprocess: rppg.detrend + butter bandpass 0.5–3Hz
        → SQI 계산 (rppg.SQI, 직전 10s 윈도우)
        → SQI < 0.3 또는 elapsed < 5s → null bundle
        → heartpy.process → RR intervals + 시간영역 HRV
        → rppg.get_prv → 주파수영역 (LF, HF, LF/HF)
        → 4개 지표 산출
        → reliability 부여
        → tick 메시지
```

### 7.2 산식

**RMSSD 스코어**
```python
rmssd = sqrt(mean(diff(rr_ms)**2))
log_v = log(max(rmssd, 1.0))
score = clip(100 - (log_v - 2.5) * 50, 0, 100)
category = calm(<30) | normal(<50) | moderate(<70) | high
```

**Baevsky SI**
```python
hist = histogram(rr_ms, bin_size=50ms)
Mo    = (max bin 중심) / 1000        # seconds
AMo   = (max bin count / N) * 100    # percent
MxDMn = (max(rr_ms) - min(rr_ms)) / 1000   # seconds
SI = AMo / (2 * Mo * MxDMn)
category = very_calm(<50) | normal(<150) | moderate(<500) | high(<900) | very_high
```

**LF/HF**
```python
prv = rppg.get_prv(bvp, sr=30)   # LF, HF, LF/HF 직접 반환
ratio = prv['LF/HF']
category = parasympathetic(<0.5) | balanced(<2.0) | sympathetic(<5.0) | highly_stressed
```

**SNS/PNS 복합** (집단 참고치 기반 z-score)
```python
REF = {rmssd: (42, 15), lfhf: (1.5, 1.0), baevsky: (100, 80), hf: (500, 300)}
sns_z = 0.6 * z(baevsky, *REF['baevsky']) + 0.4 * z(lfhf, *REF['lfhf'])
pns_z = 0.6 * z(rmssd, *REF['rmssd'])     + 0.4 * z(hf,   *REF['hf'])
sns = sigmoid(sns_z); pns = sigmoid(pns_z)
```

### 7.3 신뢰도 등급

| 지표 | insufficient | low | medium | high |
|------|--------------|-----|--------|------|
| RMSSD | t < 5s | 5–15s | 15–30s | ≥ 30s |
| Baevsky | t < 10s | 10–30s | — | — |
| LF/HF | t < 30s | 30–60s | 60–300s | ≥ 300s |
| SNS/PNS | t < 30s | 30–60s | 60–300s | ≥ 300s |

30초 측정에서 RMSSD만 `high`, 나머지는 `low/medium`. UI는 배지로 명시 표시.

### 7.4 SQI 임계

| SQI | 표시 | 동작 |
|-----|-----|-----|
| ≥ 0.7 | 녹색 | 정상 |
| 0.3 ~ 0.7 | 노랑 | 부분 신뢰 |
| < 0.3 | 빨강 | tick 지표 null |
| < 0.3 5초 이상 또는 얼굴 미검출 | — | `warn FACE_LOST` 송신 |

## 8. Testing Strategy

### Backend (pytest)

| 대상 | 종류 | 비고 |
|------|-----|-----|
| `stress/*` 순수 함수 | unit | 손계산 가능한 RR/BVP 시퀀스로 회귀 동결 |
| `session/session.py` | unit (fake InferenceEngine) | 상태 머신, 30s 타이머, 1Hz tick |
| `api/ws.py` | integration (`TestClient.websocket_connect`) | start/binary/stop/final 흐름 |
| `rppg/inference.py` | smoke | 합성 비디오로 open-rppg 연동 확인 |

커버리지 목표: `stress/` 95%+, `session/` 90%+.

### Frontend

| 종류 | 대상 |
|------|-----|
| Vitest unit | `entities/measurement/lib/reliability.ts`, `entities/stress-metric/model/thresholds.ts`, `shared/api/ws-client.ts` (mock WS) |
| Vitest component | `entities/stress-metric/ui/MetricCard.tsx`, `widgets/stress-dashboard` |
| Playwright e2e | Home → Realtime 시작 → 30s 진행 → final UI 확인 (fake webcam + fake WS 서버) |

## 9. Local Dev Workflow

### 한 번에 실행
```bash
make dev   # backend + frontend 병렬
```

### 개별 실행
```bash
# 백엔드
cd backend && uv sync && uvicorn app.main:app --reload --port 8000

# 프런트
cd frontend && npm install && npm run dev   # http://localhost:5173
```

Vite proxy로 `/ws/*`(WebSocket: `ws: true` 플래그 필수), `/api/*`가 자동 포워딩 → CORS 신경 안 써도 됨.

### 시스템 요구사항
- macOS / Linux / Windows
- Python 3.9~3.13
- Node 18+
- 웹캠
- 디스크 ~500MB (JAX + open-rppg + 모델 가중치)

## 10. Risks

| 위험 | 영향 | 완화 |
|------|-----|-----|
| open-rppg `Model`의 frame-by-frame API 미노출 | 스트리밍 추론 구조 변경 필요 | 구현 첫 spike에서 확인. fallback: 48-프레임 청크 처리 (FacePhys-Demo의 `INPUT_COUNT = 48` 관찰과 일치) |
| MediaPipe wasm 로딩 실패 | 얼굴 검출 불능 | `/public`에 로컬 호스팅 + CDN fallback |
| 사용자 환경 fps 30 미달 | BVP 샘플레이트 부족 | 클라이언트는 측정 시작 시 실측 fps를 `start.fps`에 포함. 서버는 fps ≥ 24면 받아들이되 `aggregator`에 동적 `sr` 전달. fps < 24면 `warn LOW_FPS` 송신 후 측정 거부 (필요 시 사용자에게 카메라 설정 변경 안내) |
| 30초에서 LF/HF·SNS/PNS 신뢰도 낮음 | 결과 과해석 | `reliability=low` 배지 + 학술적 권장 시간 툴팁 |
| JAX 첫 호출 컴파일 지연 | 첫 측정 시작 지연 | 서버 부팅 시 warm-up 1회 추론 |
| 다중 클라이언트 동시 접속 | 모델/state 충돌 | 두 번째 클라이언트는 close 1013(`BUSY`) 거부 |

## 11. Open Items (구현 단계 spike)

- [ ] `rppg.Model` 스트리밍 진입점 확정 (`process_video` 내부 분해 또는 fallback 청크 패턴)
- [ ] MediaPipe Tasks Vision wasm 정확한 버전/경로 (로컬 호스팅 포함)
- [ ] SNS/PNS 가중치(0.6/0.4) 데모 신호로 적절성 확인 후 조정 여지

## 12. Approval Checkpoint

이 설계 문서는 사용자 검토 대상. 승인 시 `superpowers:writing-plans` 스킬로 구현 플랜 작성으로 이행.
