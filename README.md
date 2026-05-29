# rPPG Stress Web

Local-only web demo that measures four stress indices from a 30-second webcam capture using the open-rppg FacePhys model.

## Quick Start

```bash
make install
make dev
# open http://localhost:5173
```

`make install` will run `uv sync` (backend) and `npm install` (frontend). First backend boot may take 10–30 seconds while open-rppg's JAX model JIT-compiles.

## Modes

- **실시간**: 30초 동안 BVP 파형과 4개 스트레스 지표를 라이브로 갱신
- **비디오**: 30초 측정 후 결과 페이지에서 일괄 표시

## Stress Indices

The 30-second measurement window is short for several of these metrics — each card carries an honest reliability badge.

| 지표 | 권장 측정 시간 | 30초 측정 신뢰도 |
|------|----------------|------------------|
| RMSSD 스코어 | ≥ 30s | 높음 |
| Baevsky SI | 2–5 분 | 낮음 (참고용) |
| LF/HF | ≥ 5 분 | 낮음 (참고용) |
| SNS / PNS | ≥ 5 분 | 낮음 (참고용) |

## Architecture

- Backend: FastAPI + open-rppg (FacePhys) + heartpy + scipy
- Frontend: React + Vite + TypeScript + Zustand + MediaPipe (Feature-Sliced Design)
- Transport: WebSocket binary frames (~30 fps JPEG) + 1 Hz JSON ticks
- Storage: none (one-shot per session)

See `docs/superpowers/specs/2026-05-29-rppg-stress-web-design.md` for the full design spec and `docs/superpowers/plans/2026-05-29-rppg-stress-web.md` for the implementation plan.

## E2E (optional)

```bash
cd frontend
npx playwright install chromium
npm run test:e2e
```

## Troubleshooting

- **카메라 권한 거부**: 브라우저 설정에서 `localhost`의 카메라 권한을 허용해 주세요.
- **MediaPipe 로딩 실패**: 인터넷 연결을 확인해 주세요. (현 빌드는 wasm/모델을 jsdelivr·Google Storage CDN에서 받습니다. 오프라인으로 돌리려면 `frontend/public/mediapipe/`에 자산을 자체 호스팅하고 `use-face-detector.ts`의 경로를 바꾸면 됩니다.)
- **첫 측정 시작 지연**: JAX JIT 컴파일로 인한 정상 동작 — 백엔드 부팅 로그의 "Backend ready" 메시지를 확인하세요.
- **연결 거부 (1013)**: 다른 탭/창에서 측정이 진행 중입니다 — 한쪽을 닫고 재시도하세요.

## Limitations

- 의료기기 / 임상 인증 없음. 데모/PoC 용도.
- 30초 측정은 LF/HF·SNS/PNS의 학술 권장치(5분)에 미달하므로 결과는 참고용으로만 해석하세요.
- 단일 동시 세션. 두 번째 클라이언트는 close 1013(`BUSY`)로 거부됩니다.
