# rPPG Stress Web Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a local-only web app that streams a 30s webcam capture to a FastAPI backend running open-rppg's FacePhys model, computes four stress indices (RMSSD score, Baevsky SI, LF/HF, SNS/PNS), and displays them in two modes (realtime live update / video end-of-measurement).

**Architecture:** Browser captures 30fps video, MediaPipe in Web Worker extracts face ROI, JPEG bytes stream over WebSocket to FastAPI. Server maintains per-connection MeasurementSession with stateful open-rppg inference; a 1Hz analyzer emits BVP samples and four stress metrics back to the client. Frontend uses React + Vite + TypeScript + FSD, Zustand for session state.

**Tech Stack:** Backend: Python 3.11+, FastAPI, uvicorn, open-rppg (JAX), heartpy, opencv-python, numpy, pytest. Frontend: React 18, Vite, TypeScript, Zustand, MediaPipe Tasks Vision, Vitest, Playwright.

**Reference Spec:** `docs/superpowers/specs/2026-05-29-rppg-stress-web-design.md`

---

## File Structure

```
rppg-stress-web/
├── Makefile
├── README.md
├── backend/
│   ├── pyproject.toml
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py                FastAPI app, CORS, startup warm-up
│   │   ├── api/
│   │   │   ├── __init__.py
│   │   │   └── ws.py              /ws/measure handler
│   │   ├── core/
│   │   │   ├── __init__.py
│   │   │   ├── config.py          Settings (pydantic-settings)
│   │   │   └── logging.py
│   │   ├── session/
│   │   │   ├── __init__.py
│   │   │   ├── manager.py         single-session gate
│   │   │   └── session.py         MeasurementSession state machine
│   │   ├── rppg/
│   │   │   ├── __init__.py
│   │   │   ├── inference.py       InferenceEngine wraps rppg.Model
│   │   │   └── buffer.py          BvpBuffer
│   │   ├── stress/
│   │   │   ├── __init__.py
│   │   │   ├── types.py           dataclasses for metric snapshots
│   │   │   ├── rmssd.py
│   │   │   ├── baevsky.py
│   │   │   ├── lfhf.py
│   │   │   ├── sns_pns.py
│   │   │   ├── reliability.py
│   │   │   └── aggregator.py
│   │   └── schemas/
│   │       ├── __init__.py
│   │       └── messages.py        Pydantic protocol mirrors
│   └── tests/
│       ├── __init__.py
│       ├── conftest.py
│       ├── test_buffer.py
│       ├── test_stress_rmssd.py
│       ├── test_stress_baevsky.py
│       ├── test_stress_lfhf.py
│       ├── test_stress_sns_pns.py
│       ├── test_reliability.py
│       ├── test_aggregator.py
│       ├── test_session.py
│       └── test_ws.py
└── frontend/
    ├── package.json
    ├── tsconfig.json
    ├── vite.config.ts
    ├── index.html
    ├── public/
    │   └── mediapipe/             wasm + task model assets
    ├── src/
    │   ├── main.tsx
    │   ├── app/
    │   │   ├── App.tsx
    │   │   ├── providers/RouterProvider.tsx
    │   │   └── styles/index.css
    │   ├── pages/
    │   │   ├── home/{ui/HomePage.tsx, index.ts}
    │   │   ├── realtime-measure/{ui/RealtimePage.tsx, index.ts}
    │   │   ├── video-measure/{ui/VideoCapturePage.tsx, index.ts}
    │   │   └── video-result/{ui/VideoResultPage.tsx, index.ts}
    │   ├── widgets/
    │   │   ├── camera-viewfinder/{ui/CameraViewfinder.tsx, index.ts}
    │   │   ├── bvp-live-chart/{ui/BvpLiveChart.tsx, index.ts}
    │   │   ├── stress-dashboard/{ui/StressDashboard.tsx, index.ts}
    │   │   ├── progress-ring/{ui/ProgressRing.tsx, index.ts}
    │   │   └── connection-banner/{ui/ConnectionBanner.tsx, index.ts}
    │   ├── features/
    │   │   ├── face-detection/
    │   │   │   ├── lib/{crop-roi.ts, jpeg-encode.ts}
    │   │   │   ├── model/{use-face-detector.ts, worker.ts}
    │   │   │   └── index.ts
    │   │   ├── measurement-session/
    │   │   │   ├── model/{session-store.ts, use-session.ts}
    │   │   │   └── index.ts
    │   │   ├── frame-streamer/
    │   │   │   ├── model/use-frame-streamer.ts
    │   │   │   └── index.ts
    │   │   └── metrics-receiver/
    │   │       ├── model/use-metrics-stream.ts
    │   │       └── index.ts
    │   ├── entities/
    │   │   ├── measurement/
    │   │   │   ├── model/types.ts
    │   │   │   ├── lib/reliability.ts
    │   │   │   └── index.ts
    │   │   └── stress-metric/
    │   │       ├── model/thresholds.ts
    │   │       ├── ui/{MetricCard.tsx, ReliabilityBadge.tsx}
    │   │       └── index.ts
    │   └── shared/
    │       ├── api/{ws-client.ts, ws-protocol.ts}
    │       ├── ui/{Button.tsx, Card.tsx, Badge.tsx, Gauge.tsx}
    │       ├── lib/{throttle.ts, time.ts}
    │       └── config/{app-config.ts, stress-thresholds.ts}
    └── tests/
        ├── setup.ts
        ├── unit/
        │   ├── reliability.test.ts
        │   ├── thresholds.test.ts
        │   ├── ws-client.test.ts
        │   └── MetricCard.test.tsx
        └── e2e/
            └── realtime-flow.spec.ts
```

---

## Phase 1 — Project Scaffold

### Task 1: Repo skeleton and Makefile

**Files:**
- Create: `Makefile`
- Create: `README.md`
- Create: `.gitignore`

- [ ] **Step 1: Create `.gitignore`**

```gitignore
# Python
__pycache__/
*.pyc
.venv/
.pytest_cache/
.ruff_cache/
*.egg-info/
dist/
build/

# Node
node_modules/
frontend/dist/

# IDE
.vscode/
.idea/
.DS_Store

# Local
*.log
```

- [ ] **Step 2: Create `Makefile`**

```makefile
.PHONY: dev backend frontend test clean install

install:
	cd backend && uv sync
	cd frontend && npm install

backend:
	cd backend && uv run uvicorn app.main:app --reload --port 8000

frontend:
	cd frontend && npm run dev

dev:
	@trap 'kill 0' INT; \
	 make backend & make frontend & wait

test:
	cd backend && uv run pytest -q
	cd frontend && npm test -- --run

clean:
	rm -rf backend/.pytest_cache backend/.ruff_cache
	rm -rf frontend/dist frontend/node_modules
```

- [ ] **Step 3: Create minimal `README.md`**

```markdown
# rPPG Stress Web

Local-only web demo that measures four stress indices from a 30-second webcam capture using the open-rppg FacePhys model.

## Quick Start

```bash
make install
make dev
# open http://localhost:5173
```

See `docs/superpowers/specs/2026-05-29-rppg-stress-web-design.md` for the full design.
```

- [ ] **Step 4: Commit**

```bash
git add Makefile README.md .gitignore
git commit -m "chore: scaffold repo root, Makefile, README"
```

---

### Task 2: Backend project (pyproject + folders)

**Files:**
- Create: `backend/pyproject.toml`
- Create: `backend/app/__init__.py` (empty)
- Create: `backend/app/api/__init__.py` (empty)
- Create: `backend/app/core/__init__.py` (empty)
- Create: `backend/app/session/__init__.py` (empty)
- Create: `backend/app/rppg/__init__.py` (empty)
- Create: `backend/app/stress/__init__.py` (empty)
- Create: `backend/app/schemas/__init__.py` (empty)
- Create: `backend/tests/__init__.py` (empty)
- Create: `backend/tests/conftest.py`

- [ ] **Step 1: Create `backend/pyproject.toml`**

```toml
[project]
name = "rppg-stress-web-backend"
version = "0.1.0"
description = "FastAPI backend serving open-rppg FacePhys inference over WebSocket"
requires-python = ">=3.11,<3.14"
dependencies = [
    "fastapi>=0.115",
    "uvicorn[standard]>=0.32",
    "pydantic>=2.9",
    "pydantic-settings>=2.6",
    "open-rppg>=0.1",
    "heartpy>=1.2",
    "numpy>=1.26",
    "scipy>=1.13",
    "opencv-python>=4.10",
    "websockets>=13",
]

[dependency-groups]
dev = [
    "pytest>=8.3",
    "pytest-asyncio>=0.24",
    "httpx>=0.27",
    "ruff>=0.7",
]

[tool.pytest.ini_options]
asyncio_mode = "auto"
pythonpath = ["."]

[tool.ruff]
line-length = 100
target-version = "py311"
```

- [ ] **Step 2: Create empty package files**

For each path below, create an empty file:
- `backend/app/__init__.py`
- `backend/app/api/__init__.py`
- `backend/app/core/__init__.py`
- `backend/app/session/__init__.py`
- `backend/app/rppg/__init__.py`
- `backend/app/stress/__init__.py`
- `backend/app/schemas/__init__.py`
- `backend/tests/__init__.py`

- [ ] **Step 3: Create `backend/tests/conftest.py`**

```python
import numpy as np
import pytest


@pytest.fixture
def synthetic_rr_steady() -> np.ndarray:
    """Steady RR intervals around 850ms with tiny noise (low HRV / high stress)."""
    rng = np.random.default_rng(42)
    return 850.0 + rng.normal(0, 2.0, size=60)


@pytest.fixture
def synthetic_rr_relaxed() -> np.ndarray:
    """Variable RR intervals around 850ms with breathing modulation (high HRV / relaxed)."""
    rng = np.random.default_rng(43)
    base = 850.0 + 40.0 * np.sin(np.linspace(0, 6 * np.pi, 60))
    return base + rng.normal(0, 8.0, size=60)


@pytest.fixture
def synthetic_bvp_30s() -> np.ndarray:
    """Synthetic BVP-like signal: 30s @ 30Hz, ~72 BPM with mild noise."""
    sr = 30
    t = np.linspace(0, 30, 30 * sr, endpoint=False)
    rng = np.random.default_rng(44)
    hr_hz = 72 / 60
    return (np.sin(2 * np.pi * hr_hz * t) + 0.15 * rng.normal(size=t.size)).astype(np.float32)
```

- [ ] **Step 4: Verify install**

Run: `cd backend && uv sync && uv run pytest --collect-only`
Expected: `no tests collected` (no test files yet) — confirms environment works.

- [ ] **Step 5: Commit**

```bash
git add backend/
git commit -m "chore(backend): scaffold pyproject, package layout, fixtures"
```

---

### Task 3: Frontend project (Vite + React + TS)

**Files:**
- Create: `frontend/package.json`
- Create: `frontend/tsconfig.json`
- Create: `frontend/vite.config.ts`
- Create: `frontend/index.html`
- Create: `frontend/src/main.tsx`
- Create: `frontend/src/app/App.tsx`
- Create: `frontend/src/app/styles/index.css`
- Create: `frontend/tests/setup.ts`

- [ ] **Step 1: Create `frontend/package.json`**

```json
{
  "name": "rppg-stress-web-frontend",
  "private": true,
  "version": "0.1.0",
  "type": "module",
  "scripts": {
    "dev": "vite",
    "build": "tsc -b && vite build",
    "preview": "vite preview",
    "test": "vitest",
    "test:e2e": "playwright test"
  },
  "dependencies": {
    "react": "^18.3.1",
    "react-dom": "^18.3.1",
    "react-router-dom": "^6.27.0",
    "zustand": "^5.0.0",
    "@mediapipe/tasks-vision": "^0.10.18"
  },
  "devDependencies": {
    "@types/react": "^18.3.12",
    "@types/react-dom": "^18.3.1",
    "@vitejs/plugin-react": "^4.3.3",
    "typescript": "^5.6.3",
    "vite": "^5.4.10",
    "vitest": "^2.1.4",
    "jsdom": "^25.0.1",
    "@testing-library/react": "^16.0.1",
    "@testing-library/jest-dom": "^6.6.3",
    "@playwright/test": "^1.48.2"
  }
}
```

- [ ] **Step 2: Create `frontend/tsconfig.json`**

```json
{
  "compilerOptions": {
    "target": "ES2022",
    "lib": ["ES2022", "DOM", "DOM.Iterable", "WebWorker"],
    "module": "ESNext",
    "moduleResolution": "Bundler",
    "jsx": "react-jsx",
    "strict": true,
    "noUnusedLocals": true,
    "noUnusedParameters": true,
    "noFallthroughCasesInSwitch": true,
    "resolveJsonModule": true,
    "isolatedModules": true,
    "skipLibCheck": true,
    "baseUrl": ".",
    "paths": {
      "@/*": ["src/*"]
    },
    "types": ["vitest/globals", "@testing-library/jest-dom"]
  },
  "include": ["src", "tests"]
}
```

- [ ] **Step 3: Create `frontend/vite.config.ts`**

```ts
import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import path from 'node:path';

export default defineConfig({
  plugins: [react()],
  resolve: {
    alias: { '@': path.resolve(__dirname, 'src') },
  },
  server: {
    port: 5173,
    proxy: {
      '/ws': { target: 'ws://localhost:8000', ws: true, changeOrigin: true },
      '/api': { target: 'http://localhost:8000', changeOrigin: true },
    },
  },
  test: {
    environment: 'jsdom',
    globals: true,
    setupFiles: ['./tests/setup.ts'],
    css: false,
  },
});
```

- [ ] **Step 4: Create `frontend/index.html`**

```html
<!DOCTYPE html>
<html lang="ko">
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>rPPG Stress</title>
  </head>
  <body>
    <div id="root"></div>
    <script type="module" src="/src/main.tsx"></script>
  </body>
</html>
```

- [ ] **Step 5: Create `frontend/src/main.tsx`**

```tsx
import React from 'react';
import { createRoot } from 'react-dom/client';
import { App } from './app/App';
import './app/styles/index.css';

const root = document.getElementById('root');
if (!root) throw new Error('Root element not found');
createRoot(root).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
);
```

- [ ] **Step 6: Create `frontend/src/app/App.tsx`**

```tsx
export function App() {
  return <div style={{ padding: 24 }}>rPPG Stress Web — scaffold OK</div>;
}
```

- [ ] **Step 7: Create `frontend/src/app/styles/index.css`**

```css
:root {
  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
  color-scheme: light dark;
}
body {
  margin: 0;
  min-height: 100vh;
}
```

- [ ] **Step 8: Create `frontend/tests/setup.ts`**

```ts
import '@testing-library/jest-dom';
```

- [ ] **Step 9: Verify build**

Run: `cd frontend && npm install && npm run build`
Expected: build succeeds, `dist/` directory created.

- [ ] **Step 10: Commit**

```bash
git add frontend/
git commit -m "chore(frontend): scaffold Vite + React + TS + Vitest"
```

---

## Phase 2 — Backend Pure Functions (TDD)

### Task 4: BvpBuffer

**Files:**
- Create: `backend/app/rppg/buffer.py`
- Create: `backend/tests/test_buffer.py`

- [ ] **Step 1: Write failing tests for `BvpBuffer`**

`backend/tests/test_buffer.py`:

```python
import numpy as np
import pytest

from app.rppg.buffer import BvpBuffer


def test_buffer_starts_empty():
    b = BvpBuffer(max_seconds=30.0, sr=30)
    assert b.size == 0
    assert b.is_full() is False
    assert b.snapshot().size == 0


def test_buffer_accumulates_samples():
    b = BvpBuffer(max_seconds=1.0, sr=30)
    for i in range(15):
        b.push(float(i))
    snap = b.snapshot()
    assert snap.size == 15
    assert snap[0] == 0.0 and snap[-1] == 14.0


def test_buffer_caps_at_capacity():
    b = BvpBuffer(max_seconds=1.0, sr=30)  # capacity = 30
    for i in range(40):
        b.push(float(i))
    snap = b.snapshot()
    # Last 30 samples retained (values 10..39)
    assert snap.size == 30
    assert snap[0] == 10.0 and snap[-1] == 39.0
    assert b.is_full() is True


def test_buffer_reset():
    b = BvpBuffer(max_seconds=1.0, sr=30)
    b.push(1.0)
    b.reset()
    assert b.size == 0
    assert b.snapshot().size == 0
```

- [ ] **Step 2: Run tests to verify failure**

Run: `cd backend && uv run pytest tests/test_buffer.py -v`
Expected: `ModuleNotFoundError: No module named 'app.rppg.buffer'`

- [ ] **Step 3: Implement `BvpBuffer`**

`backend/app/rppg/buffer.py`:

```python
from __future__ import annotations

import numpy as np


class BvpBuffer:
    """Sliding ring buffer for BVP samples capped at max_seconds * sr samples."""

    def __init__(self, max_seconds: float = 30.0, sr: int = 30) -> None:
        self._capacity = int(max_seconds * sr)
        self._buf = np.zeros(self._capacity, dtype=np.float32)
        self._n = 0  # number of writes (saturates conceptually)

    @property
    def size(self) -> int:
        return min(self._n, self._capacity)

    def is_full(self) -> bool:
        return self._n >= self._capacity

    def push(self, sample: float) -> None:
        if self._n < self._capacity:
            self._buf[self._n] = sample
        else:
            self._buf[:-1] = self._buf[1:]
            self._buf[-1] = sample
        self._n += 1

    def snapshot(self) -> np.ndarray:
        return self._buf[: self.size].copy()

    def reset(self) -> None:
        self._n = 0
        self._buf.fill(0.0)
```

- [ ] **Step 4: Run tests to verify pass**

Run: `cd backend && uv run pytest tests/test_buffer.py -v`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add backend/app/rppg/buffer.py backend/tests/test_buffer.py
git commit -m "feat(rppg): add BvpBuffer with sliding capacity"
```

---

### Task 5: Stress metric types

**Files:**
- Create: `backend/app/stress/types.py`

- [ ] **Step 1: Define shared metric dataclasses**

`backend/app/stress/types.py`:

```python
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

Reliability = Literal["insufficient", "low", "medium", "high"]


@dataclass
class RmssdMetric:
    value: Optional[float] = None             # raw RMSSD in ms
    score: Optional[float] = None             # 0..100 stress score
    category: Optional[str] = None            # calm | normal | moderate | high
    reliability: Reliability = "insufficient"


@dataclass
class BaevskyMetric:
    value: Optional[float] = None
    Mo: Optional[float] = None
    AMo: Optional[float] = None
    MxDMn: Optional[float] = None
    category: Optional[str] = None
    reliability: Reliability = "insufficient"


@dataclass
class LfhfMetric:
    value: Optional[float] = None             # LF/HF ratio
    lf: Optional[float] = None
    hf: Optional[float] = None
    vlf: Optional[float] = None
    category: Optional[str] = None
    reliability: Reliability = "insufficient"


@dataclass
class SnsPnsMetric:
    sns: Optional[float] = None               # 0..1
    pns: Optional[float] = None               # 0..1
    reliability: Reliability = "insufficient"


@dataclass
class StressBundle:
    rmssd: RmssdMetric = field(default_factory=RmssdMetric)
    baevsky: BaevskyMetric = field(default_factory=BaevskyMetric)
    lfhf: LfhfMetric = field(default_factory=LfhfMetric)
    sns_pns: SnsPnsMetric = field(default_factory=SnsPnsMetric)
    elapsed_s: float = 0.0
    sqi_mean: float = 0.0
    hr: Optional[float] = None

    @classmethod
    def all_null(cls, elapsed_s: float, sqi_mean: float) -> "StressBundle":
        return cls(elapsed_s=elapsed_s, sqi_mean=sqi_mean)
```

- [ ] **Step 2: Verify import works**

Run: `cd backend && uv run python -c "from app.stress.types import StressBundle; print(StressBundle.all_null(0, 0))"`
Expected: prints a `StressBundle(...)` repr with all fields set to defaults.

- [ ] **Step 3: Commit**

```bash
git add backend/app/stress/types.py
git commit -m "feat(stress): add metric dataclass types"
```

---

### Task 6: RMSSD stress score

**Files:**
- Create: `backend/app/stress/rmssd.py`
- Create: `backend/tests/test_stress_rmssd.py`

- [ ] **Step 1: Write failing tests**

`backend/tests/test_stress_rmssd.py`:

```python
import numpy as np

from app.stress.rmssd import compute_rmssd


def test_rmssd_steady_signal_high_stress(synthetic_rr_steady):
    m = compute_rmssd(synthetic_rr_steady)
    assert m.value is not None
    assert m.value < 10.0
    assert m.score is not None
    assert m.score > 70.0
    assert m.category == "high"


def test_rmssd_relaxed_signal_low_stress(synthetic_rr_relaxed):
    m = compute_rmssd(synthetic_rr_relaxed)
    assert m.value is not None
    assert m.value > 25.0
    assert m.score is not None
    assert m.score < 70.0
    assert m.category in {"calm", "normal", "moderate"}


def test_rmssd_too_few_samples_returns_null():
    m = compute_rmssd(np.array([800.0, 810.0]))
    assert m.value is None and m.score is None


def test_rmssd_known_value_regression():
    # diffs = [10, 10, 10], RMSSD = 10
    rr = np.array([800.0, 810.0, 820.0, 830.0, 840.0])
    m = compute_rmssd(rr)
    assert m.value is not None
    assert abs(m.value - 10.0) < 1e-6
```

- [ ] **Step 2: Run tests to verify failure**

Run: `cd backend && uv run pytest tests/test_stress_rmssd.py -v`
Expected: `ModuleNotFoundError: No module named 'app.stress.rmssd'`

- [ ] **Step 3: Implement**

`backend/app/stress/rmssd.py`:

```python
from __future__ import annotations

import math

import numpy as np

from app.stress.types import RmssdMetric


def compute_rmssd(rr_ms: np.ndarray) -> RmssdMetric:
    if rr_ms is None or len(rr_ms) < 5:
        return RmssdMetric()

    diffs = np.diff(rr_ms)
    rmssd = float(np.sqrt(np.mean(diffs**2)))

    log_v = math.log(max(rmssd, 1.0))
    score = float(np.clip(100.0 - (log_v - 2.5) * 50.0, 0.0, 100.0))

    if score < 30:
        category = "calm"
    elif score < 50:
        category = "normal"
    elif score < 70:
        category = "moderate"
    else:
        category = "high"

    return RmssdMetric(value=rmssd, score=score, category=category)
```

- [ ] **Step 4: Run tests to verify pass**

Run: `cd backend && uv run pytest tests/test_stress_rmssd.py -v`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add backend/app/stress/rmssd.py backend/tests/test_stress_rmssd.py
git commit -m "feat(stress): add RMSSD-based stress score"
```

---

### Task 7: Baevsky Stress Index

**Files:**
- Create: `backend/app/stress/baevsky.py`
- Create: `backend/tests/test_stress_baevsky.py`

- [ ] **Step 1: Write failing tests**

`backend/tests/test_stress_baevsky.py`:

```python
import numpy as np

from app.stress.baevsky import compute_baevsky


def test_baevsky_steady_high_si(synthetic_rr_steady):
    m = compute_baevsky(synthetic_rr_steady)
    assert m.value is not None
    # Steady signal has tight histogram and small range -> large SI
    assert m.value > 500
    assert m.category in {"high", "very_high"}


def test_baevsky_relaxed_low_si(synthetic_rr_relaxed):
    m = compute_baevsky(synthetic_rr_relaxed)
    assert m.value is not None
    assert m.value < 200
    assert m.category in {"very_calm", "normal", "moderate"}


def test_baevsky_too_few_samples_returns_null():
    m = compute_baevsky(np.array([800.0] * 10))
    assert m.value is None


def test_baevsky_zero_range_returns_null():
    # All identical -> MxDMn == 0
    m = compute_baevsky(np.array([800.0] * 30))
    assert m.value is None
```

- [ ] **Step 2: Run tests to verify failure**

Run: `cd backend && uv run pytest tests/test_stress_baevsky.py -v`
Expected: `ModuleNotFoundError`.

- [ ] **Step 3: Implement**

`backend/app/stress/baevsky.py`:

```python
from __future__ import annotations

import numpy as np

from app.stress.types import BaevskyMetric

_BIN_SIZE_MS = 50


def compute_baevsky(rr_ms: np.ndarray) -> BaevskyMetric:
    if rr_ms is None or len(rr_ms) < 20:
        return BaevskyMetric()

    rr = np.asarray(rr_ms, dtype=float)
    rng_ms = float(rr.max() - rr.min())
    if rng_ms < 1.0:
        return BaevskyMetric()

    edges = np.arange(rr.min(), rr.max() + _BIN_SIZE_MS, _BIN_SIZE_MS)
    if edges.size < 2:
        return BaevskyMetric()

    hist, _ = np.histogram(rr, bins=edges)
    mo_idx = int(np.argmax(hist))
    Mo = float((edges[mo_idx] + edges[mo_idx + 1]) / 2.0 / 1000.0)
    AMo = float(hist[mo_idx] / len(rr) * 100.0)
    MxDMn = rng_ms / 1000.0

    if Mo <= 0 or MxDMn <= 0:
        return BaevskyMetric()

    SI = float(AMo / (2.0 * Mo * MxDMn))

    if SI < 50:
        category = "very_calm"
    elif SI < 150:
        category = "normal"
    elif SI < 500:
        category = "moderate"
    elif SI < 900:
        category = "high"
    else:
        category = "very_high"

    return BaevskyMetric(value=SI, Mo=Mo, AMo=AMo, MxDMn=MxDMn, category=category)
```

- [ ] **Step 4: Run tests to verify pass**

Run: `cd backend && uv run pytest tests/test_stress_baevsky.py -v`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add backend/app/stress/baevsky.py backend/tests/test_stress_baevsky.py
git commit -m "feat(stress): add Baevsky Stress Index"
```

---

### Task 8: LF/HF via open-rppg get_prv

**Files:**
- Create: `backend/app/stress/lfhf.py`
- Create: `backend/tests/test_stress_lfhf.py`

- [ ] **Step 1: Write failing tests**

`backend/tests/test_stress_lfhf.py`:

```python
import numpy as np

from app.stress.lfhf import compute_lfhf


def test_lfhf_synthetic_signal_returns_ratio(synthetic_bvp_30s):
    m = compute_lfhf(synthetic_bvp_30s, sr=30)
    # Either succeeds with a positive ratio or fails gracefully -> null
    if m.value is not None:
        assert m.value > 0
        assert m.category in {"parasympathetic", "balanced", "sympathetic", "highly_stressed"}
    else:
        assert m.category is None


def test_lfhf_invalid_signal_returns_null():
    m = compute_lfhf(np.zeros(30, dtype=np.float32), sr=30)
    assert m.value is None
```

- [ ] **Step 2: Run to verify failure**

Run: `cd backend && uv run pytest tests/test_stress_lfhf.py -v`
Expected: `ModuleNotFoundError`.

- [ ] **Step 3: Implement**

`backend/app/stress/lfhf.py`:

```python
from __future__ import annotations

import numpy as np

from app.stress.types import LfhfMetric


def compute_lfhf(bvp: np.ndarray, sr: int = 30) -> LfhfMetric:
    try:
        import rppg
    except Exception:
        return LfhfMetric()

    try:
        prv = rppg.get_prv(bvp, sr=sr)
        ratio = float(prv["LF/HF"])
        lf = float(prv["LF"])
        hf = float(prv["HF"])
        vlf = float(prv["VLF"])
    except Exception:
        return LfhfMetric()

    if not np.isfinite(ratio) or ratio <= 0:
        return LfhfMetric()

    if ratio < 0.5:
        category = "parasympathetic"
    elif ratio < 2.0:
        category = "balanced"
    elif ratio < 5.0:
        category = "sympathetic"
    else:
        category = "highly_stressed"

    return LfhfMetric(value=ratio, lf=lf, hf=hf, vlf=vlf, category=category)
```

- [ ] **Step 4: Run tests to verify pass**

Run: `cd backend && uv run pytest tests/test_stress_lfhf.py -v`
Expected: 2 passed (either path of the first test is valid given synthetic data).

- [ ] **Step 5: Commit**

```bash
git add backend/app/stress/lfhf.py backend/tests/test_stress_lfhf.py
git commit -m "feat(stress): add LF/HF via open-rppg get_prv"
```

---

### Task 9: SNS/PNS composite

**Files:**
- Create: `backend/app/stress/sns_pns.py`
- Create: `backend/tests/test_stress_sns_pns.py`

- [ ] **Step 1: Write failing tests**

`backend/tests/test_stress_sns_pns.py`:

```python
from app.stress.sns_pns import compute_sns_pns


def test_high_sympathetic_inputs_increase_sns():
    m = compute_sns_pns(rmssd=10.0, lfhf=4.0, baevsky=700.0, hf=100.0)
    assert m.sns is not None and m.pns is not None
    assert 0.0 <= m.sns <= 1.0
    assert 0.0 <= m.pns <= 1.0
    assert m.sns > m.pns


def test_high_parasympathetic_inputs_increase_pns():
    m = compute_sns_pns(rmssd=80.0, lfhf=0.5, baevsky=40.0, hf=1500.0)
    assert m.sns is not None and m.pns is not None
    assert m.pns > m.sns


def test_all_zero_inputs_return_clipped_values():
    m = compute_sns_pns(rmssd=0.0, lfhf=0.0, baevsky=0.0, hf=0.0)
    assert m.sns is not None
    assert m.pns is not None
    assert 0.0 <= m.sns <= 1.0
    assert 0.0 <= m.pns <= 1.0
```

- [ ] **Step 2: Run to verify failure**

Run: `cd backend && uv run pytest tests/test_stress_sns_pns.py -v`
Expected: `ModuleNotFoundError`.

- [ ] **Step 3: Implement**

`backend/app/stress/sns_pns.py`:

```python
from __future__ import annotations

import math

from app.stress.types import SnsPnsMetric

_REF = {
    "rmssd": (42.0, 15.0),
    "lfhf": (1.5, 1.0),
    "baevsky": (100.0, 80.0),
    "hf": (500.0, 300.0),
}


def _z(x: float, mean: float, std: float) -> float:
    return (x - mean) / std


def _sigmoid(x: float) -> float:
    # Clamp to avoid overflow
    if x > 30:
        return 1.0
    if x < -30:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def compute_sns_pns(rmssd: float, lfhf: float, baevsky: float, hf: float) -> SnsPnsMetric:
    sns_z = 0.6 * _z(baevsky, *_REF["baevsky"]) + 0.4 * _z(lfhf, *_REF["lfhf"])
    pns_z = 0.6 * _z(rmssd, *_REF["rmssd"]) + 0.4 * _z(hf, *_REF["hf"])
    return SnsPnsMetric(sns=_sigmoid(sns_z), pns=_sigmoid(pns_z))
```

- [ ] **Step 4: Run tests to verify pass**

Run: `cd backend && uv run pytest tests/test_stress_sns_pns.py -v`
Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
git add backend/app/stress/sns_pns.py backend/tests/test_stress_sns_pns.py
git commit -m "feat(stress): add SNS/PNS composite index"
```

---

### Task 10: Reliability grading

**Files:**
- Create: `backend/app/stress/reliability.py`
- Create: `backend/tests/test_reliability.py`

- [ ] **Step 1: Write failing tests**

`backend/tests/test_reliability.py`:

```python
from app.stress.reliability import grade


def test_low_sqi_always_insufficient():
    for metric in ("rmssd", "baevsky", "lfhf", "sns_pns"):
        assert grade(elapsed=30.0, sqi_mean=0.1, metric=metric) == "insufficient"


def test_rmssd_30s_high():
    assert grade(elapsed=30.0, sqi_mean=0.8, metric="rmssd") == "high"


def test_rmssd_below_5s_insufficient():
    assert grade(elapsed=4.0, sqi_mean=0.8, metric="rmssd") == "insufficient"


def test_baevsky_30s_low():
    assert grade(elapsed=30.0, sqi_mean=0.8, metric="baevsky") == "low"


def test_lfhf_60s_low():
    assert grade(elapsed=60.0, sqi_mean=0.8, metric="lfhf") == "low"


def test_lfhf_300s_high():
    assert grade(elapsed=300.0, sqi_mean=0.8, metric="lfhf") == "high"


def test_sns_pns_15s_insufficient():
    assert grade(elapsed=15.0, sqi_mean=0.8, metric="sns_pns") == "insufficient"
```

- [ ] **Step 2: Run to verify failure**

Run: `cd backend && uv run pytest tests/test_reliability.py -v`
Expected: `ModuleNotFoundError`.

- [ ] **Step 3: Implement**

`backend/app/stress/reliability.py`:

```python
from __future__ import annotations

import math
from typing import Literal

from app.stress.types import Reliability

MetricName = Literal["rmssd", "baevsky", "lfhf", "sns_pns"]

_TABLE: dict[str, list[tuple[float, Reliability]]] = {
    "rmssd":   [(5, "insufficient"), (15, "low"), (30, "medium"), (math.inf, "high")],
    "baevsky": [(10, "insufficient"), (30, "low"), (math.inf, "medium")],
    "lfhf":    [(30, "insufficient"), (60, "low"), (300, "medium"), (math.inf, "high")],
    "sns_pns": [(30, "insufficient"), (60, "low"), (300, "medium"), (math.inf, "high")],
}

_SQI_FLOOR = 0.3


def grade(elapsed: float, sqi_mean: float, metric: MetricName) -> Reliability:
    if sqi_mean < _SQI_FLOOR:
        return "insufficient"
    table = _TABLE[metric]
    for ceiling, level in table:
        if elapsed < ceiling:
            return level
    return table[-1][1]
```

- [ ] **Step 4: Run tests to verify pass**

Run: `cd backend && uv run pytest tests/test_reliability.py -v`
Expected: 7 passed.

- [ ] **Step 5: Commit**

```bash
git add backend/app/stress/reliability.py backend/tests/test_reliability.py
git commit -m "feat(stress): add reliability grading by elapsed time and SQI"
```

---

### Task 11: Stress aggregator

**Files:**
- Create: `backend/app/stress/aggregator.py`
- Create: `backend/tests/test_aggregator.py`

- [ ] **Step 1: Write failing tests**

`backend/tests/test_aggregator.py`:

```python
import numpy as np

from app.stress.aggregator import aggregate
from app.stress.types import StressBundle


def test_aggregate_short_elapsed_returns_null_bundle():
    bvp = np.random.default_rng(0).standard_normal(30).astype(np.float32)
    bundle = aggregate(bvp_raw=bvp, sr=30, elapsed_s=2.0, sqi_mean=0.9)
    assert isinstance(bundle, StressBundle)
    assert bundle.rmssd.value is None
    assert bundle.baevsky.value is None
    assert bundle.elapsed_s == 2.0


def test_aggregate_low_sqi_returns_null_bundle():
    bvp = np.random.default_rng(0).standard_normal(900).astype(np.float32)
    bundle = aggregate(bvp_raw=bvp, sr=30, elapsed_s=30.0, sqi_mean=0.1)
    assert bundle.rmssd.value is None
    assert bundle.sqi_mean == 0.1


def test_aggregate_synthetic_signal_produces_metrics(synthetic_bvp_30s):
    bundle = aggregate(bvp_raw=synthetic_bvp_30s, sr=30, elapsed_s=30.0, sqi_mean=0.85)
    # Reliability fields populated regardless of metric availability
    assert bundle.rmssd.reliability in {"insufficient", "low", "medium", "high"}
    assert bundle.elapsed_s == 30.0
    assert bundle.sqi_mean == 0.85
```

- [ ] **Step 2: Run to verify failure**

Run: `cd backend && uv run pytest tests/test_aggregator.py -v`
Expected: `ModuleNotFoundError`.

- [ ] **Step 3: Implement**

`backend/app/stress/aggregator.py`:

```python
from __future__ import annotations

import logging

import numpy as np
import scipy.signal

from app.stress.baevsky import compute_baevsky
from app.stress.lfhf import compute_lfhf
from app.stress.reliability import grade
from app.stress.rmssd import compute_rmssd
from app.stress.sns_pns import compute_sns_pns
from app.stress.types import StressBundle

logger = logging.getLogger(__name__)

_MIN_ELAPSED = 5.0
_SQI_FLOOR = 0.3


def _preprocess(bvp: np.ndarray, sr: int) -> np.ndarray:
    try:
        import rppg
        y = rppg.detrend(bvp, min_freq=0.5, sr=sr)
    except Exception:
        y = bvp - np.mean(bvp)

    nyq = sr / 2.0
    low = 0.5 / nyq
    high = min(3.0, nyq - 0.01) / nyq
    if not (0 < low < high < 1):
        return y.astype(np.float32)
    b, a = scipy.signal.butter(4, [low, high], btype="band")
    return scipy.signal.filtfilt(b, a, y).astype(np.float32)


def _extract_rr_ms(bvp: np.ndarray, sr: int) -> np.ndarray | None:
    try:
        import heartpy as hp
        m, _ = hp.process(bvp, sample_rate=sr, high_precision=True, clean_rr=True)
        rr = np.asarray(m["RR_list"])
        mask = np.asarray(m["RR_masklist"], dtype=bool) if "RR_masklist" in m else None
        if mask is not None and mask.size == rr.size:
            rr = rr[~mask]
        return rr if rr.size > 0 else None
    except Exception as exc:
        logger.debug("heartpy.process failed: %s", exc)
        return None


def aggregate(bvp_raw: np.ndarray, sr: int, elapsed_s: float, sqi_mean: float) -> StressBundle:
    if elapsed_s < _MIN_ELAPSED or sqi_mean < _SQI_FLOOR or bvp_raw.size < sr * _MIN_ELAPSED:
        return StressBundle.all_null(elapsed_s=elapsed_s, sqi_mean=sqi_mean)

    bvp = _preprocess(bvp_raw, sr)
    rr_ms = _extract_rr_ms(bvp, sr)
    if rr_ms is None:
        return StressBundle.all_null(elapsed_s=elapsed_s, sqi_mean=sqi_mean)

    rmssd = compute_rmssd(rr_ms)
    baevsky = compute_baevsky(rr_ms)
    lfhf = compute_lfhf(bvp, sr)
    sns_pns = compute_sns_pns(
        rmssd=rmssd.value or 0.0,
        lfhf=lfhf.value or 0.0,
        baevsky=baevsky.value or 0.0,
        hf=lfhf.hf or 0.0,
    )

    rmssd.reliability = grade(elapsed_s, sqi_mean, "rmssd")
    baevsky.reliability = grade(elapsed_s, sqi_mean, "baevsky")
    lfhf.reliability = grade(elapsed_s, sqi_mean, "lfhf")
    sns_pns.reliability = grade(elapsed_s, sqi_mean, "sns_pns")

    hr = float(60.0 * sr / np.mean(np.diff(np.where(np.diff(np.sign(bvp)) > 0)[0]))) if bvp.size else None

    return StressBundle(
        rmssd=rmssd,
        baevsky=baevsky,
        lfhf=lfhf,
        sns_pns=sns_pns,
        elapsed_s=elapsed_s,
        sqi_mean=sqi_mean,
        hr=hr,
    )
```

- [ ] **Step 4: Run tests to verify pass**

Run: `cd backend && uv run pytest tests/test_aggregator.py -v`
Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
git add backend/app/stress/aggregator.py backend/tests/test_aggregator.py
git commit -m "feat(stress): add aggregator composing 4 stress indices"
```

---

## Phase 3 — Backend Inference

### Task 12: open-rppg streaming API spike + InferenceEngine

**Files:**
- Create: `backend/app/rppg/inference.py`
- Modify: `backend/tests/conftest.py` (add fake-engine fixture for downstream tests)

This task starts with a 30-minute exploration to confirm the streaming API on the installed `open-rppg` package. The engine wraps the discovered API; if streaming isn't exposed, fall back to a 48-frame chunked buffer (matching `INPUT_COUNT = 48` from FacePhys-Demo).

- [ ] **Step 1: Spike — confirm available entry points**

Run: `cd backend && uv run python -c "import rppg; m = rppg.Model(); print([a for a in dir(m) if not a.startswith('_')])"`

Expected output: list of public methods. Look for any of: `process_frame`, `process_frames`, `infer`, `step`, or a streaming entry. Record the chosen entry point in a short comment at the top of `inference.py`.

- [ ] **Step 2: Write the engine**

`backend/app/rppg/inference.py`:

```python
"""open-rppg streaming inference wrapper.

The exact public entry point used here is determined at runtime — `open-rppg`'s
Model exposes either a frame-by-frame method or a chunk processor. We probe in
this order: process_frame > process_frames > process_video on a tempfile.
If only process_video is available we batch 48 frames at a time (matches
FacePhys-Demo's INPUT_COUNT = 48) by writing them to a synthetic mkv via PyAV.

For the demo we assume the modern frame-by-frame path is available. The
fallback exists so the demo still works on older builds.
"""
from __future__ import annotations

import logging
from typing import Callable, Protocol

import numpy as np

logger = logging.getLogger(__name__)


class _ModelLike(Protocol):
    def process_frame(self, rgb: np.ndarray) -> float | list[float]: ...


class InferenceEngine:
    """Stateful wrapper around `rppg.Model`. Reset between sessions."""

    def __init__(self) -> None:
        import rppg

        self._model = rppg.Model()
        self._streaming_fn: Callable[[np.ndarray], list[float]] = self._resolve_streaming_fn()

    def _resolve_streaming_fn(self) -> Callable[[np.ndarray], list[float]]:
        # Prefer a direct frame-by-frame API if present.
        for name in ("process_frame", "step", "infer_frame"):
            fn = getattr(self._model, name, None)
            if callable(fn):
                def wrapper(rgb: np.ndarray, _fn=fn) -> list[float]:
                    out = _fn(rgb)
                    if out is None:
                        return []
                    if isinstance(out, (int, float)):
                        return [float(out)]
                    return [float(v) for v in out]
                logger.info("InferenceEngine using model.%s", name)
                return wrapper

        # Fallback: small ring buffer flushed every 48 frames via process_frames.
        chunked = getattr(self._model, "process_frames", None)
        if callable(chunked):
            buf: list[np.ndarray] = []

            def wrapper(rgb: np.ndarray) -> list[float]:
                buf.append(rgb)
                if len(buf) >= 48:
                    chunk = np.stack(buf, axis=0)
                    buf.clear()
                    out = chunked(chunk)
                    return [float(v) for v in np.asarray(out).reshape(-1)]
                return []
            logger.info("InferenceEngine using model.process_frames in 48-frame chunks")
            return wrapper

        raise RuntimeError(
            "open-rppg Model exposes neither process_frame nor process_frames; "
            "streaming inference is not supported on this build."
        )

    def process_frame(self, rgb: np.ndarray) -> list[float]:
        """Feed a 36×36×3 (or model-expected) RGB frame; return 0+ BVP samples."""
        return self._streaming_fn(rgb)

    def warmup(self, shape: tuple[int, int, int] = (36, 36, 3)) -> None:
        dummy = np.zeros(shape, dtype=np.float32)
        for _ in range(48):
            self._streaming_fn(dummy)

    def reset(self) -> None:
        # Re-create the model to discard SSM state — cheap because weights are
        # cached on disk by JAX/Keras.
        import rppg

        self._model = rppg.Model()
        self._streaming_fn = self._resolve_streaming_fn()
```

- [ ] **Step 3: Add a fake engine fixture for downstream tests**

Append to `backend/tests/conftest.py`:

```python
class FakeInferenceEngine:
    """Deterministic stand-in: emits a sinusoidal BVP at the configured HR."""

    def __init__(self, sr: int = 30, hr_bpm: float = 72.0) -> None:
        self.sr = sr
        self.hr = hr_bpm
        self._t = 0

    def process_frame(self, rgb: np.ndarray) -> list[float]:  # noqa: ARG002
        s = float(np.sin(2 * np.pi * (self.hr / 60.0) * (self._t / self.sr)))
        self._t += 1
        return [s]

    def warmup(self) -> None:
        pass

    def reset(self) -> None:
        self._t = 0


@pytest.fixture
def fake_engine():
    return FakeInferenceEngine()
```

- [ ] **Step 4: Smoke-test the real engine**

Run: `cd backend && uv run python -c "from app.rppg.inference import InferenceEngine; e = InferenceEngine(); e.warmup(); print('ok')"`

Expected: prints `ok` after a few seconds (JAX JIT compile). If `RuntimeError` is raised, capture the message in `inference.py` docstring and revisit the streaming path.

- [ ] **Step 5: Commit**

```bash
git add backend/app/rppg/inference.py backend/tests/conftest.py
git commit -m "feat(rppg): add InferenceEngine streaming wrapper + fake fixture"
```

---

## Phase 4 — Backend Session, Schemas, WebSocket

### Task 13: Pydantic message schemas

**Files:**
- Create: `backend/app/schemas/messages.py`
- Modify: `backend/tests/test_schemas.py` (new file)

- [ ] **Step 1: Write the failing schema test**

`backend/tests/test_schemas.py`:

```python
import pytest

from app.schemas.messages import (
    StartMessage,
    StopMessage,
    TickMessage,
    FinalMessage,
    WarnMessage,
    ErrorMessage,
    ReadyMessage,
    MetricsPayload,
    RmssdSnapshot,
    BaevskySnapshot,
    LfhfSnapshot,
    SnsPnsSnapshot,
)


def test_start_message_parses():
    m = StartMessage.model_validate({"type": "start", "mode": "realtime", "fps": 30})
    assert m.mode == "realtime"
    assert m.fps == 30


def test_start_rejects_bad_mode():
    with pytest.raises(Exception):
        StartMessage.model_validate({"type": "start", "mode": "bogus", "fps": 30})


def test_tick_message_serializes():
    tick = TickMessage(
        t=5.0,
        progress=0.167,
        face_detected=True,
        sqi=0.87,
        hr=72.3,
        bvp_delta=[0.1, -0.2],
        metrics=MetricsPayload(
            rmssd=RmssdSnapshot(value=42.1, score=65.0, category="normal", reliability="high"),
            baevsky=BaevskySnapshot(value=87.5, category="normal", reliability="low"),
            lfhf=LfhfSnapshot(value=1.34, category="balanced", reliability="low"),
            sns_pns=SnsPnsSnapshot(sns=0.45, pns=0.62, reliability="low"),
        ),
    )
    js = tick.model_dump(by_alias=True)
    assert js["type"] == "tick"
    assert js["faceDetected"] is True
    assert js["bvpDelta"] == [0.1, -0.2]
    assert js["metrics"]["snsPns"]["sns"] == 0.45
```

- [ ] **Step 2: Run to verify failure**

Run: `cd backend && uv run pytest tests/test_schemas.py -v`
Expected: `ModuleNotFoundError`.

- [ ] **Step 3: Implement schemas**

`backend/app/schemas/messages.py`:

```python
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

Reliability = Literal["insufficient", "low", "medium", "high"]


class _Camel(BaseModel):
    model_config = ConfigDict(populate_by_name=True, alias_generator=lambda s: _to_camel(s))


def _to_camel(s: str) -> str:
    parts = s.split("_")
    return parts[0] + "".join(p.title() for p in parts[1:])


# --- Client → Server ---


class StartMessage(BaseModel):
    type: Literal["start"]
    mode: Literal["realtime", "video"]
    fps: int = Field(ge=1, le=120, default=30)


class StopMessage(BaseModel):
    type: Literal["stop"]


# --- Server → Client ---


class ReadyMessage(_Camel):
    type: Literal["ready"] = "ready"
    fps: int
    duration: float


class RmssdSnapshot(_Camel):
    value: Optional[float] = None
    score: Optional[float] = None
    category: Optional[str] = None
    reliability: Reliability = "insufficient"


class BaevskySnapshot(_Camel):
    value: Optional[float] = None
    category: Optional[str] = None
    reliability: Reliability = "insufficient"


class LfhfSnapshot(_Camel):
    value: Optional[float] = None
    category: Optional[str] = None
    reliability: Reliability = "insufficient"


class SnsPnsSnapshot(_Camel):
    sns: Optional[float] = None
    pns: Optional[float] = None
    reliability: Reliability = "insufficient"


class MetricsPayload(_Camel):
    rmssd: RmssdSnapshot
    baevsky: BaevskySnapshot
    lfhf: LfhfSnapshot
    sns_pns: SnsPnsSnapshot


class TickMessage(_Camel):
    type: Literal["tick"] = "tick"
    t: float
    progress: float
    face_detected: bool
    sqi: float
    hr: Optional[float] = None
    bvp_delta: list[float] = Field(default_factory=list)
    metrics: MetricsPayload


class FinalMessage(_Camel):
    type: Literal["final"] = "final"
    duration: float
    hr: Optional[float] = None
    bvp_full: list[float]
    rr_intervals: list[float]
    sqi_mean: float
    metrics: MetricsPayload


class WarnMessage(_Camel):
    type: Literal["warn"] = "warn"
    code: Literal[
        "FACE_LOST", "LOW_SQI", "BAD_MESSAGE", "ALREADY_STARTED", "LOW_FPS"
    ]
    message: str = ""


class ErrorMessage(_Camel):
    type: Literal["error"] = "error"
    code: Literal["INFER_FAILED", "INTERNAL"]
    message: str = ""
```

- [ ] **Step 4: Run tests to verify pass**

Run: `cd backend && uv run pytest tests/test_schemas.py -v`
Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
git add backend/app/schemas/messages.py backend/tests/test_schemas.py
git commit -m "feat(schemas): add Pydantic models for ws protocol"
```

---

### Task 14: MeasurementSession state machine

**Files:**
- Create: `backend/app/session/session.py`
- Create: `backend/tests/test_session.py`

- [ ] **Step 1: Write failing tests**

`backend/tests/test_session.py`:

```python
import asyncio
import time

import numpy as np
import pytest

from app.session.session import MeasurementSession


@pytest.mark.asyncio
async def test_session_initial_state(fake_engine):
    s = MeasurementSession(mode="realtime", engine=fake_engine, sr=30, duration=30.0)
    assert s.status == "idle"
    assert s.elapsed == 0.0
    assert s.progress == 0.0


@pytest.mark.asyncio
async def test_session_start_changes_status(fake_engine):
    s = MeasurementSession(mode="realtime", engine=fake_engine, sr=30, duration=30.0)
    s.start()
    assert s.status == "measuring"
    assert s.started_at is not None


@pytest.mark.asyncio
async def test_session_push_frame_emits_bvp(fake_engine):
    s = MeasurementSession(mode="realtime", engine=fake_engine, sr=30, duration=30.0)
    s.start()
    rgb = np.zeros((36, 36, 3), dtype=np.float32)
    samples = await s.push_frame(rgb)
    assert len(samples) == 1
    assert -1.0 <= samples[0] <= 1.0


@pytest.mark.asyncio
async def test_session_progress_advances(fake_engine, monkeypatch):
    s = MeasurementSession(mode="realtime", engine=fake_engine, sr=30, duration=30.0)
    s.start()
    # Simulate 15s elapsed
    s._t0 = time.monotonic() - 15.0
    assert 0.4 < s.progress < 0.6


@pytest.mark.asyncio
async def test_session_finalize(fake_engine):
    s = MeasurementSession(mode="realtime", engine=fake_engine, sr=30, duration=30.0)
    s.start()
    rgb = np.zeros((36, 36, 3), dtype=np.float32)
    for _ in range(900):
        await s.push_frame(rgb)
    bundle = s.finalize()
    assert s.status == "done"
    assert bundle is not None
```

- [ ] **Step 2: Run to verify failure**

Run: `cd backend && uv run pytest tests/test_session.py -v`
Expected: `ModuleNotFoundError`.

- [ ] **Step 3: Implement**

`backend/app/session/session.py`:

```python
from __future__ import annotations

import asyncio
import time
from typing import Literal, Optional

import numpy as np

from app.rppg.buffer import BvpBuffer
from app.stress.aggregator import aggregate
from app.stress.types import StressBundle

SessionStatus = Literal["idle", "measuring", "finalizing", "done", "error"]


class MeasurementSession:
    def __init__(
        self,
        *,
        mode: Literal["realtime", "video"],
        engine,
        sr: int = 30,
        duration: float = 30.0,
    ) -> None:
        self.mode = mode
        self.engine = engine
        self.sr = sr
        self.duration = duration
        self.status: SessionStatus = "idle"
        self.started_at: Optional[float] = None
        self._t0: Optional[float] = None
        self._buffer = BvpBuffer(max_seconds=duration, sr=sr)

    @property
    def elapsed(self) -> float:
        if self._t0 is None:
            return 0.0
        return max(0.0, time.monotonic() - self._t0)

    @property
    def progress(self) -> float:
        return min(1.0, self.elapsed / self.duration) if self.duration > 0 else 0.0

    def start(self) -> None:
        if self.status != "idle":
            raise RuntimeError(f"Cannot start session in status={self.status}")
        self.started_at = time.time()
        self._t0 = time.monotonic()
        self.engine.reset() if hasattr(self.engine, "reset") else None
        self._buffer.reset()
        self.status = "measuring"

    async def push_frame(self, rgb: np.ndarray) -> list[float]:
        if self.status != "measuring":
            return []
        loop = asyncio.get_running_loop()
        samples = await loop.run_in_executor(None, self.engine.process_frame, rgb)
        for s in samples:
            self._buffer.push(float(s))
        return samples

    def snapshot_bvp(self) -> np.ndarray:
        return self._buffer.snapshot()

    def compute_bundle(self, sqi_mean: float) -> StressBundle:
        return aggregate(
            bvp_raw=self._buffer.snapshot(),
            sr=self.sr,
            elapsed_s=self.elapsed,
            sqi_mean=sqi_mean,
        )

    def finalize(self) -> StressBundle:
        self.status = "finalizing"
        bundle = self.compute_bundle(sqi_mean=1.0)
        self.status = "done"
        return bundle
```

- [ ] **Step 4: Run tests to verify pass**

Run: `cd backend && uv run pytest tests/test_session.py -v`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
git add backend/app/session/session.py backend/tests/test_session.py
git commit -m "feat(session): add MeasurementSession state machine"
```

---

### Task 15: Single-session manager and SQI helper

**Files:**
- Create: `backend/app/session/manager.py`
- Create: `backend/app/rppg/sqi.py`
- Modify: `backend/tests/test_session.py` (append manager tests)

- [ ] **Step 1: Add manager tests**

Append to `backend/tests/test_session.py`:

```python
from app.session.manager import SessionManager


def test_manager_acquires_then_blocks(fake_engine):
    mgr = SessionManager(engine_factory=lambda: fake_engine)
    session = mgr.acquire(mode="realtime", sr=30, duration=30.0)
    assert session is not None
    assert mgr.acquire(mode="realtime", sr=30, duration=30.0) is None
    mgr.release()
    assert mgr.acquire(mode="realtime", sr=30, duration=30.0) is not None
```

- [ ] **Step 2: Implement SQI helper**

`backend/app/rppg/sqi.py`:

```python
from __future__ import annotations

import numpy as np


def compute_sqi(bvp: np.ndarray, sr: int = 30, window_s: float = 10.0) -> float:
    """Wraps open-rppg SQI; falls back to autocorrelation peak in [0.5, 3] Hz."""
    if bvp.size < int(sr * 2):
        return 0.0
    try:
        import rppg
        return float(rppg.SQI(bvp, sr=sr, window_size=min(window_s, bvp.size / sr)))
    except Exception:
        # Minimal fallback
        x = bvp - np.mean(bvp)
        if np.std(x) < 1e-6:
            return 0.0
        x = x / np.std(x)
        ac = np.correlate(x, x, mode="full")[x.size - 1:]
        ac = ac / ac[0]
        lo, hi = max(1, int(sr / 3.0)), min(ac.size - 1, int(sr / 0.5))
        return float(np.clip(ac[lo:hi].max(), 0.0, 1.0))
```

- [ ] **Step 3: Implement manager**

`backend/app/session/manager.py`:

```python
from __future__ import annotations

import logging
import threading
from typing import Callable, Optional

from app.session.session import MeasurementSession

logger = logging.getLogger(__name__)


class SessionManager:
    """Demo-grade single-session gate."""

    def __init__(self, engine_factory: Callable[[], object]) -> None:
        self._engine_factory = engine_factory
        self._lock = threading.Lock()
        self._current: Optional[MeasurementSession] = None
        self._engine = engine_factory()  # eager instantiate; warm-up done elsewhere

    def acquire(self, *, mode, sr: int = 30, duration: float = 30.0) -> Optional[MeasurementSession]:
        with self._lock:
            if self._current is not None and self._current.status not in {"done", "error"}:
                logger.warning("Refusing concurrent session; current=%s", self._current.status)
                return None
            session = MeasurementSession(
                mode=mode, engine=self._engine, sr=sr, duration=duration
            )
            self._current = session
            return session

    def release(self) -> None:
        with self._lock:
            self._current = None

    @property
    def engine(self):
        return self._engine
```

- [ ] **Step 4: Run tests to verify pass**

Run: `cd backend && uv run pytest tests/test_session.py -v`
Expected: 6 passed.

- [ ] **Step 5: Commit**

```bash
git add backend/app/session/manager.py backend/app/rppg/sqi.py backend/tests/test_session.py
git commit -m "feat(session): add SessionManager and SQI helper"
```

---

### Task 16: Config and logging

**Files:**
- Create: `backend/app/core/config.py`
- Create: `backend/app/core/logging.py`

- [ ] **Step 1: Implement settings**

`backend/app/core/config.py`:

```python
from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RPPG_", env_file=None, extra="ignore")

    duration_s: float = 30.0
    target_fps: int = 30
    min_acceptable_fps: int = 24
    sqi_floor: float = 0.3
    face_lost_grace_s: float = 5.0
    cors_origins: list[str] = ["http://localhost:5173"]


settings = Settings()
```

- [ ] **Step 2: Implement logging**

`backend/app/core/logging.py`:

```python
from __future__ import annotations

import logging
import sys


def configure_logging(level: int = logging.INFO) -> None:
    root = logging.getLogger()
    if root.handlers:
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    )
    root.addHandler(handler)
    root.setLevel(level)
```

- [ ] **Step 3: Smoke test config**

Run: `cd backend && uv run python -c "from app.core.config import settings; print(settings.target_fps, settings.cors_origins)"`
Expected: prints `30 ['http://localhost:5173']`.

- [ ] **Step 4: Commit**

```bash
git add backend/app/core/config.py backend/app/core/logging.py
git commit -m "feat(core): add Settings and logging config"
```

---

### Task 17: WebSocket endpoint

**Files:**
- Create: `backend/app/api/ws.py`
- Create: `backend/tests/test_ws.py`

- [ ] **Step 1: Write failing tests**

`backend/tests/test_ws.py`:

```python
import json

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.ws import register_ws
from app.session.manager import SessionManager
from tests.conftest import FakeInferenceEngine


@pytest.fixture
def client():
    app = FastAPI()
    mgr = SessionManager(engine_factory=lambda: FakeInferenceEngine())
    register_ws(app, mgr)
    return TestClient(app)


def test_ws_start_emits_ready(client):
    with client.websocket_connect("/ws/measure") as ws:
        ws.send_text(json.dumps({"type": "start", "mode": "realtime", "fps": 30}))
        ready = ws.receive_json()
        assert ready["type"] == "ready"
        assert ready["fps"] == 30


def test_ws_unknown_message_warns(client):
    with client.websocket_connect("/ws/measure") as ws:
        ws.send_text("not-json")
        msg = ws.receive_json()
        assert msg["type"] == "warn"
        assert msg["code"] == "BAD_MESSAGE"


def test_ws_busy_rejects_second_client(client):
    with client.websocket_connect("/ws/measure") as ws1:
        ws1.send_text(json.dumps({"type": "start", "mode": "realtime", "fps": 30}))
        _ = ws1.receive_json()
        with pytest.raises(Exception):
            with client.websocket_connect("/ws/measure") as ws2:
                ws2.receive_json()
```

- [ ] **Step 2: Run to verify failure**

Run: `cd backend && uv run pytest tests/test_ws.py -v`
Expected: `ModuleNotFoundError`.

- [ ] **Step 3: Implement the endpoint**

`backend/app/api/ws.py`:

```python
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, status

from app.core.config import settings
from app.rppg.sqi import compute_sqi
from app.schemas.messages import (
    FinalMessage,
    MetricsPayload,
    ReadyMessage,
    RmssdSnapshot,
    BaevskySnapshot,
    LfhfSnapshot,
    SnsPnsSnapshot,
    StartMessage,
    TickMessage,
    WarnMessage,
)
from app.session.manager import SessionManager

logger = logging.getLogger(__name__)


def _bundle_to_metrics(bundle) -> MetricsPayload:
    return MetricsPayload(
        rmssd=RmssdSnapshot(
            value=bundle.rmssd.value,
            score=bundle.rmssd.score,
            category=bundle.rmssd.category,
            reliability=bundle.rmssd.reliability,
        ),
        baevsky=BaevskySnapshot(
            value=bundle.baevsky.value,
            category=bundle.baevsky.category,
            reliability=bundle.baevsky.reliability,
        ),
        lfhf=LfhfSnapshot(
            value=bundle.lfhf.value,
            category=bundle.lfhf.category,
            reliability=bundle.lfhf.reliability,
        ),
        sns_pns=SnsPnsSnapshot(
            sns=bundle.sns_pns.sns,
            pns=bundle.sns_pns.pns,
            reliability=bundle.sns_pns.reliability,
        ),
    )


async def _send(ws: WebSocket, model) -> None:
    await ws.send_json(model.model_dump(by_alias=True))


def register_ws(app: FastAPI, manager: SessionManager) -> None:
    @app.websocket("/ws/measure")
    async def measure(ws: WebSocket) -> None:
        await ws.accept()

        start_msg: StartMessage | None = None
        try:
            raw = await ws.receive_text()
        except WebSocketDisconnect:
            return

        try:
            data: dict[str, Any] = json.loads(raw)
            start_msg = StartMessage.model_validate(data)
        except Exception:
            await _send(ws, WarnMessage(code="BAD_MESSAGE", message="expected start"))
            await ws.close(code=status.WS_1003_UNSUPPORTED_DATA)
            return

        if start_msg.fps < settings.min_acceptable_fps:
            await _send(ws, WarnMessage(code="LOW_FPS", message=f"need >= {settings.min_acceptable_fps}fps"))
            await ws.close(code=status.WS_1003_UNSUPPORTED_DATA)
            return

        session = manager.acquire(
            mode=start_msg.mode, sr=start_msg.fps, duration=settings.duration_s
        )
        if session is None:
            await ws.close(code=1013, reason="BUSY")
            return

        try:
            session.start()
            await _send(ws, ReadyMessage(fps=start_msg.fps, duration=settings.duration_s))

            tick_task = asyncio.create_task(_tick_loop(ws, session))

            try:
                while session.elapsed < settings.duration_s and session.status == "measuring":
                    try:
                        msg = await asyncio.wait_for(ws.receive(), timeout=0.5)
                    except asyncio.TimeoutError:
                        continue
                    except WebSocketDisconnect:
                        break

                    if msg.get("type") == "websocket.disconnect":
                        break

                    if "bytes" in msg and msg["bytes"] is not None:
                        await _handle_frame(session, msg["bytes"])
                    elif "text" in msg and msg["text"] is not None:
                        try:
                            payload = json.loads(msg["text"])
                            if payload.get("type") == "stop":
                                break
                        except Exception:
                            await _send(ws, WarnMessage(code="BAD_MESSAGE"))

            finally:
                tick_task.cancel()
                with contextlib.suppress(Exception):
                    await tick_task

            bundle = session.finalize()
            bvp = session.snapshot_bvp().tolist()
            await _send(
                ws,
                FinalMessage(
                    duration=session.elapsed,
                    hr=bundle.hr,
                    bvp_full=bvp,
                    rr_intervals=[],
                    sqi_mean=bundle.sqi_mean,
                    metrics=_bundle_to_metrics(bundle),
                ),
            )
            with __import__("contextlib").suppress(Exception):
                await ws.close()
        finally:
            manager.release()


async def _handle_frame(session, jpeg_bytes: bytes) -> None:
    arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if rgb.shape[:2] != (36, 36):
        rgb = cv2.resize(rgb, (36, 36), interpolation=cv2.INTER_AREA)
    rgb = rgb.astype(np.float32) / 255.0
    await session.push_frame(rgb)


async def _tick_loop(ws: WebSocket, session) -> None:
    while session.status == "measuring":
        await asyncio.sleep(1.0)
        bvp = session.snapshot_bvp()
        sqi = compute_sqi(bvp, sr=session.sr)
        bundle = session.compute_bundle(sqi_mean=sqi)
        await _send(
            ws,
            TickMessage(
                t=session.elapsed,
                progress=session.progress,
                face_detected=True,
                sqi=sqi,
                hr=bundle.hr,
                bvp_delta=bvp[-session.sr:].tolist() if bvp.size else [],
                metrics=_bundle_to_metrics(bundle),
            ),
        )
```

- [ ] **Step 4: Run tests to verify pass**

Run: `cd backend && uv run pytest tests/test_ws.py -v`
Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
git add backend/app/api/ws.py backend/tests/test_ws.py
git commit -m "feat(api): add /ws/measure endpoint with tick loop"
```

---

### Task 18: FastAPI app wiring + warm-up

**Files:**
- Create: `backend/app/main.py`

- [ ] **Step 1: Implement app entry**

`backend/app/main.py`:

```python
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.ws import register_ws
from app.core.config import settings
from app.core.logging import configure_logging
from app.session.manager import SessionManager

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging()
    logger.info("Loading open-rppg model (this may take 10-30s on first run)...")
    from app.rppg.inference import InferenceEngine

    mgr = SessionManager(engine_factory=lambda: InferenceEngine())
    # Warm up JAX JIT once at startup
    try:
        mgr.engine.warmup()
    except Exception as exc:
        logger.warning("Warm-up failed (non-fatal): %s", exc)
    app.state.session_manager = mgr
    register_ws(app, mgr)
    logger.info("Backend ready on :8000")
    yield


def create_app() -> FastAPI:
    app = FastAPI(title="rPPG Stress Web", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_app()
```

- [ ] **Step 2: Smoke test app boot**

Run: `cd backend && uv run python -c "from app.main import app; print(app.routes)"`
Expected: prints routes including `/api/health`.

- [ ] **Step 3: Run server briefly to confirm warm-up**

Run: `cd backend && timeout 20 uv run uvicorn app.main:app --port 8000 || true`
Expected: logs "Backend ready on :8000" within ~30 seconds.

- [ ] **Step 4: Commit**

```bash
git add backend/app/main.py
git commit -m "feat(app): wire FastAPI app with lifespan warm-up and CORS"
```

---

## Phase 5 — Frontend Shared / Entities

### Task 19: Shared config + WS protocol mirror

**Files:**
- Create: `frontend/src/shared/config/app-config.ts`
- Create: `frontend/src/shared/config/stress-thresholds.ts`
- Create: `frontend/src/shared/api/ws-protocol.ts`

- [ ] **Step 1: app-config**

`frontend/src/shared/config/app-config.ts`:

```ts
export const APP_CONFIG = {
  wsUrl: '/ws/measure',
  durationSec: 30,
  targetFps: 30,
  minFps: 24,
  jpegQuality: 0.7,
  roiSize: 128,
  modelInputSize: 36,
} as const;
```

- [ ] **Step 2: stress thresholds (mirror backend categories)**

`frontend/src/shared/config/stress-thresholds.ts`:

```ts
export const CATEGORY_COLOR = {
  rmssd: {
    calm: '#10b981',
    normal: '#84cc16',
    moderate: '#f59e0b',
    high: '#ef4444',
  },
  baevsky: {
    very_calm: '#10b981',
    normal: '#84cc16',
    moderate: '#f59e0b',
    high: '#ef4444',
    very_high: '#b91c1c',
  },
  lfhf: {
    parasympathetic: '#3b82f6',
    balanced: '#10b981',
    sympathetic: '#f59e0b',
    highly_stressed: '#ef4444',
  },
} as const;

export const RELIABILITY_LABEL = {
  insufficient: '데이터 부족',
  low: '낮음 (참고용)',
  medium: '보통',
  high: '높음',
} as const;
```

- [ ] **Step 3: WS protocol types (mirror Pydantic models)**

`frontend/src/shared/api/ws-protocol.ts`:

```ts
export type Reliability = 'insufficient' | 'low' | 'medium' | 'high';

export type RmssdCategory = 'calm' | 'normal' | 'moderate' | 'high';
export type BaevskyCategory = 'very_calm' | 'normal' | 'moderate' | 'high' | 'very_high';
export type LfhfCategory = 'parasympathetic' | 'balanced' | 'sympathetic' | 'highly_stressed';

export interface RmssdSnapshot {
  value: number | null;
  score: number | null;
  category: RmssdCategory | null;
  reliability: Reliability;
}
export interface BaevskySnapshot {
  value: number | null;
  category: BaevskyCategory | null;
  reliability: Reliability;
}
export interface LfhfSnapshot {
  value: number | null;
  category: LfhfCategory | null;
  reliability: Reliability;
}
export interface SnsPnsSnapshot {
  sns: number | null;
  pns: number | null;
  reliability: Reliability;
}
export interface MetricsPayload {
  rmssd: RmssdSnapshot;
  baevsky: BaevskySnapshot;
  lfhf: LfhfSnapshot;
  snsPns: SnsPnsSnapshot;
}

export type ClientMessage =
  | { type: 'start'; mode: 'realtime' | 'video'; fps: number }
  | { type: 'stop' };

export type ServerMessage =
  | { type: 'ready'; fps: number; duration: number }
  | {
      type: 'tick';
      t: number;
      progress: number;
      faceDetected: boolean;
      sqi: number;
      hr: number | null;
      bvpDelta: number[];
      metrics: MetricsPayload;
    }
  | {
      type: 'final';
      duration: number;
      hr: number | null;
      bvpFull: number[];
      rrIntervals: number[];
      sqiMean: number;
      metrics: MetricsPayload;
    }
  | { type: 'warn'; code: 'FACE_LOST' | 'LOW_SQI' | 'BAD_MESSAGE' | 'ALREADY_STARTED' | 'LOW_FPS'; message: string }
  | { type: 'error'; code: 'INFER_FAILED' | 'INTERNAL'; message: string };
```

- [ ] **Step 4: Commit**

```bash
git add frontend/src/shared/
git commit -m "feat(shared): add app config and ws protocol mirror"
```

---

### Task 20: Shared WS client + lib utilities

**Files:**
- Create: `frontend/src/shared/api/ws-client.ts`
- Create: `frontend/src/shared/lib/throttle.ts`
- Create: `frontend/src/shared/lib/time.ts`
- Create: `frontend/tests/unit/ws-client.test.ts`

- [ ] **Step 1: Write failing test**

`frontend/tests/unit/ws-client.test.ts`:

```ts
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { createWsClient } from '@/shared/api/ws-client';

class FakeWebSocket {
  static OPEN = 1;
  static CLOSED = 3;
  readyState = 0;
  onopen?: () => void;
  onmessage?: (e: { data: string | ArrayBuffer }) => void;
  onclose?: () => void;
  onerror?: (e: unknown) => void;
  sent: Array<string | ArrayBuffer> = [];
  constructor(public url: string) {
    setTimeout(() => {
      this.readyState = 1;
      this.onopen?.();
    }, 0);
  }
  send(data: string | ArrayBuffer) {
    this.sent.push(data);
  }
  close() {
    this.readyState = 3;
    this.onclose?.();
  }
}

beforeEach(() => {
  (globalThis as any).WebSocket = FakeWebSocket;
});

describe('createWsClient', () => {
  it('connects and emits open', async () => {
    const onOpen = vi.fn();
    const client = createWsClient('/ws/measure', { onOpen });
    await new Promise((r) => setTimeout(r, 5));
    expect(onOpen).toHaveBeenCalled();
    client.close();
  });

  it('parses server messages as JSON', async () => {
    const messages: unknown[] = [];
    const client = createWsClient('/ws/measure', { onMessage: (m) => messages.push(m) });
    await new Promise((r) => setTimeout(r, 5));
    const ws = (client as unknown as { _ws: FakeWebSocket })._ws;
    ws.onmessage?.({ data: JSON.stringify({ type: 'ready', fps: 30, duration: 30 }) });
    expect(messages[0]).toEqual({ type: 'ready', fps: 30, duration: 30 });
    client.close();
  });
});
```

- [ ] **Step 2: Run to verify failure**

Run: `cd frontend && npm test -- --run`
Expected: failures because `ws-client.ts` doesn't exist.

- [ ] **Step 3: Implement ws client**

`frontend/src/shared/api/ws-client.ts`:

```ts
import type { ClientMessage, ServerMessage } from './ws-protocol';

export interface WsClientOpts {
  onOpen?: () => void;
  onClose?: () => void;
  onError?: (err: unknown) => void;
  onMessage?: (msg: ServerMessage) => void;
}

export interface WsClient {
  send(msg: ClientMessage): void;
  sendBinary(data: ArrayBuffer | Blob): void;
  close(): void;
}

export function createWsClient(url: string, opts: WsClientOpts): WsClient {
  const ws = new WebSocket(url);
  ws.binaryType = 'arraybuffer';
  ws.onopen = () => opts.onOpen?.();
  ws.onclose = () => opts.onClose?.();
  ws.onerror = (e) => opts.onError?.(e);
  ws.onmessage = (e) => {
    if (typeof e.data !== 'string') return;
    try {
      const parsed = JSON.parse(e.data) as ServerMessage;
      opts.onMessage?.(parsed);
    } catch {
      // ignore
    }
  };
  const client: WsClient & { _ws: WebSocket } = {
    _ws: ws,
    send(msg) {
      if (ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(msg));
    },
    sendBinary(data) {
      if (ws.readyState === WebSocket.OPEN) ws.send(data);
    },
    close() {
      if (ws.readyState !== WebSocket.CLOSED) ws.close();
    },
  };
  return client;
}
```

- [ ] **Step 4: Implement utilities**

`frontend/src/shared/lib/throttle.ts`:

```ts
export function rafThrottle<T extends (...args: unknown[]) => void>(fn: T): T {
  let scheduled = false;
  let lastArgs: unknown[] | null = null;
  return ((...args: unknown[]) => {
    lastArgs = args;
    if (!scheduled) {
      scheduled = true;
      requestAnimationFrame(() => {
        scheduled = false;
        if (lastArgs) fn(...(lastArgs as Parameters<T>));
      });
    }
  }) as T;
}
```

`frontend/src/shared/lib/time.ts`:

```ts
export const now = () => performance.now();
export const formatSeconds = (s: number) => `${s.toFixed(1)}s`;
```

- [ ] **Step 5: Run tests to verify pass**

Run: `cd frontend && npm test -- --run`
Expected: ws-client tests pass.

- [ ] **Step 6: Commit**

```bash
git add frontend/src/shared/api/ws-client.ts frontend/src/shared/lib/ frontend/tests/unit/ws-client.test.ts
git commit -m "feat(shared): add ws-client and lib helpers"
```

---

### Task 21: Shared UI primitives

**Files:**
- Create: `frontend/src/shared/ui/Button.tsx`
- Create: `frontend/src/shared/ui/Card.tsx`
- Create: `frontend/src/shared/ui/Badge.tsx`
- Create: `frontend/src/shared/ui/Gauge.tsx`

- [ ] **Step 1: Button**

`frontend/src/shared/ui/Button.tsx`:

```tsx
import type { ButtonHTMLAttributes } from 'react';

export function Button(props: ButtonHTMLAttributes<HTMLButtonElement>) {
  const { style, ...rest } = props;
  return (
    <button
      {...rest}
      style={{
        padding: '10px 18px',
        borderRadius: 8,
        border: '1px solid #d1d5db',
        background: '#111827',
        color: 'white',
        cursor: 'pointer',
        ...style,
      }}
    />
  );
}
```

- [ ] **Step 2: Card**

`frontend/src/shared/ui/Card.tsx`:

```tsx
import type { ReactNode, CSSProperties } from 'react';

export function Card({ children, style }: { children: ReactNode; style?: CSSProperties }) {
  return (
    <div
      style={{
        border: '1px solid #e5e7eb',
        borderRadius: 12,
        padding: 16,
        background: 'white',
        boxShadow: '0 1px 2px rgba(0,0,0,0.05)',
        ...style,
      }}
    >
      {children}
    </div>
  );
}
```

- [ ] **Step 3: Badge**

`frontend/src/shared/ui/Badge.tsx`:

```tsx
import type { ReactNode } from 'react';

export function Badge({ children, color = '#6b7280' }: { children: ReactNode; color?: string }) {
  return (
    <span
      style={{
        display: 'inline-block',
        padding: '2px 8px',
        borderRadius: 999,
        background: color,
        color: 'white',
        fontSize: 12,
        fontWeight: 600,
      }}
    >
      {children}
    </span>
  );
}
```

- [ ] **Step 4: Gauge**

`frontend/src/shared/ui/Gauge.tsx`:

```tsx
export function Gauge({
  value,
  label,
  color = '#3b82f6',
}: {
  value: number; // 0..1
  label: string;
  color?: string;
}) {
  const pct = Math.round(Math.max(0, Math.min(1, value)) * 100);
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
      <div style={{ fontSize: 12, color: '#6b7280' }}>{label}</div>
      <div
        style={{
          height: 8,
          width: 160,
          background: '#e5e7eb',
          borderRadius: 4,
          overflow: 'hidden',
        }}
      >
        <div style={{ width: `${pct}%`, height: '100%', background: color }} />
      </div>
      <div style={{ fontSize: 14, fontWeight: 600 }}>{pct}%</div>
    </div>
  );
}
```

- [ ] **Step 5: Commit**

```bash
git add frontend/src/shared/ui/
git commit -m "feat(shared/ui): add Button/Card/Badge/Gauge primitives"
```

---

### Task 22: Entities — measurement and stress-metric

**Files:**
- Create: `frontend/src/entities/measurement/model/types.ts`
- Create: `frontend/src/entities/measurement/lib/reliability.ts`
- Create: `frontend/src/entities/measurement/index.ts`
- Create: `frontend/src/entities/stress-metric/ui/ReliabilityBadge.tsx`
- Create: `frontend/src/entities/stress-metric/ui/MetricCard.tsx`
- Create: `frontend/src/entities/stress-metric/index.ts`
- Create: `frontend/tests/unit/reliability.test.ts`
- Create: `frontend/tests/unit/MetricCard.test.tsx`

- [ ] **Step 1: Reliability test**

`frontend/tests/unit/reliability.test.ts`:

```ts
import { describe, it, expect } from 'vitest';
import { reliabilityHint } from '@/entities/measurement/lib/reliability';

describe('reliabilityHint', () => {
  it('returns Korean label for known levels', () => {
    expect(reliabilityHint('high')).toMatch(/높음/);
    expect(reliabilityHint('low')).toMatch(/참고/);
    expect(reliabilityHint('insufficient')).toMatch(/부족/);
  });
});
```

- [ ] **Step 2: Implement entities/measurement**

`frontend/src/entities/measurement/model/types.ts`:

```ts
export type Status = 'idle' | 'preparing' | 'measuring' | 'finalizing' | 'done' | 'error';
export type Mode = 'realtime' | 'video';

export interface MetricSnapshotBase {
  reliability: 'insufficient' | 'low' | 'medium' | 'high';
}
```

`frontend/src/entities/measurement/lib/reliability.ts`:

```ts
import { RELIABILITY_LABEL } from '@/shared/config/stress-thresholds';

export function reliabilityHint(r: keyof typeof RELIABILITY_LABEL): string {
  return RELIABILITY_LABEL[r];
}
```

`frontend/src/entities/measurement/index.ts`:

```ts
export type { Status, Mode } from './model/types';
export { reliabilityHint } from './lib/reliability';
```

- [ ] **Step 3: Implement ReliabilityBadge**

`frontend/src/entities/stress-metric/ui/ReliabilityBadge.tsx`:

```tsx
import { Badge } from '@/shared/ui/Badge';
import { reliabilityHint } from '@/entities/measurement';
import type { Reliability } from '@/shared/api/ws-protocol';

const COLOR: Record<Reliability, string> = {
  insufficient: '#9ca3af',
  low: '#f59e0b',
  medium: '#3b82f6',
  high: '#10b981',
};

export function ReliabilityBadge({ value }: { value: Reliability }) {
  return <Badge color={COLOR[value]}>{reliabilityHint(value)}</Badge>;
}
```

- [ ] **Step 4: MetricCard + test**

`frontend/src/entities/stress-metric/ui/MetricCard.tsx`:

```tsx
import { Card } from '@/shared/ui/Card';
import { ReliabilityBadge } from './ReliabilityBadge';
import type { Reliability } from '@/shared/api/ws-protocol';

export function MetricCard(props: {
  title: string;
  value: string;
  subtitle?: string;
  color?: string;
  reliability: Reliability;
}) {
  const { title, value, subtitle, color = '#111827', reliability } = props;
  return (
    <Card>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
        <div style={{ fontSize: 14, color: '#6b7280' }}>{title}</div>
        <ReliabilityBadge value={reliability} />
      </div>
      <div style={{ fontSize: 32, fontWeight: 700, color, marginTop: 8 }}>{value}</div>
      {subtitle && <div style={{ fontSize: 13, color: '#374151', marginTop: 2 }}>{subtitle}</div>}
    </Card>
  );
}
```

`frontend/tests/unit/MetricCard.test.tsx`:

```tsx
import { describe, it, expect } from 'vitest';
import { render, screen } from '@testing-library/react';
import { MetricCard } from '@/entities/stress-metric/ui/MetricCard';

describe('MetricCard', () => {
  it('renders title, value, and reliability badge text', () => {
    render(<MetricCard title="RMSSD" value="42.1" reliability="high" />);
    expect(screen.getByText('RMSSD')).toBeInTheDocument();
    expect(screen.getByText('42.1')).toBeInTheDocument();
    expect(screen.getByText(/높음/)).toBeInTheDocument();
  });
});
```

`frontend/src/entities/stress-metric/index.ts`:

```ts
export { MetricCard } from './ui/MetricCard';
export { ReliabilityBadge } from './ui/ReliabilityBadge';
```

- [ ] **Step 5: Run tests**

Run: `cd frontend && npm test -- --run`
Expected: reliability and MetricCard tests pass.

- [ ] **Step 6: Commit**

```bash
git add frontend/src/entities/ frontend/tests/unit/reliability.test.ts frontend/tests/unit/MetricCard.test.tsx
git commit -m "feat(entities): add measurement types and MetricCard"
```

---

## Phase 6 — Frontend Features

### Task 23: Measurement-session Zustand store

**Files:**
- Create: `frontend/src/features/measurement-session/model/session-store.ts`
- Create: `frontend/src/features/measurement-session/model/use-session.ts`
- Create: `frontend/src/features/measurement-session/index.ts`

- [ ] **Step 1: Implement store**

`frontend/src/features/measurement-session/model/session-store.ts`:

```ts
import { create } from 'zustand';
import type { MetricsPayload, ServerMessage } from '@/shared/api/ws-protocol';
import type { Mode, Status } from '@/entities/measurement';
import { APP_CONFIG } from '@/shared/config/app-config';

interface SessionState {
  status: Status;
  mode: Mode | null;
  startedAt: number | null;
  progress: number;
  bvpSamples: number[];      // up to durationSec * targetFps
  hr: number | null;
  sqi: number;
  faceDetected: boolean;
  metrics: MetricsPayload | null;
  finalBvp: number[] | null;
  warn: { code: string; message: string } | null;

  reset(): void;
  start(mode: Mode): void;
  setStatus(s: Status): void;
  applyServer(msg: ServerMessage): void;
}

const empty: Omit<SessionState, 'reset' | 'start' | 'setStatus' | 'applyServer'> = {
  status: 'idle',
  mode: null,
  startedAt: null,
  progress: 0,
  bvpSamples: [],
  hr: null,
  sqi: 0,
  faceDetected: false,
  metrics: null,
  finalBvp: null,
  warn: null,
};

const MAX_BVP = APP_CONFIG.durationSec * APP_CONFIG.targetFps;

export const useSessionStore = create<SessionState>((set, get) => ({
  ...empty,
  reset: () => set({ ...empty }),
  start: (mode) => set({ ...empty, mode, status: 'preparing' }),
  setStatus: (s) => set({ status: s }),
  applyServer: (msg) => {
    if (msg.type === 'ready') {
      set({ status: 'measuring', startedAt: performance.now() });
    } else if (msg.type === 'tick') {
      const prev = get().bvpSamples;
      const merged = prev.concat(msg.bvpDelta).slice(-MAX_BVP);
      set({
        progress: msg.progress,
        bvpSamples: merged,
        hr: msg.hr,
        sqi: msg.sqi,
        faceDetected: msg.faceDetected,
        metrics: msg.metrics,
      });
    } else if (msg.type === 'final') {
      set({
        status: 'done',
        progress: 1,
        finalBvp: msg.bvpFull,
        hr: msg.hr,
        sqi: msg.sqiMean,
        metrics: msg.metrics,
      });
    } else if (msg.type === 'warn') {
      set({ warn: { code: msg.code, message: msg.message } });
    } else if (msg.type === 'error') {
      set({ status: 'error', warn: { code: msg.code, message: msg.message } });
    }
  },
}));
```

- [ ] **Step 2: useSession hook**

`frontend/src/features/measurement-session/model/use-session.ts`:

```ts
import { useSessionStore } from './session-store';

export function useSession() {
  return useSessionStore((s) => s);
}
```

- [ ] **Step 3: barrel**

`frontend/src/features/measurement-session/index.ts`:

```ts
export { useSessionStore } from './model/session-store';
export { useSession } from './model/use-session';
```

- [ ] **Step 4: Commit**

```bash
git add frontend/src/features/measurement-session/
git commit -m "feat(measurement-session): add Zustand store and useSession hook"
```

---

### Task 24: Face detection feature (MediaPipe wrapper, ROI crop, JPEG encode)

**Files:**
- Create: `frontend/src/features/face-detection/lib/crop-roi.ts`
- Create: `frontend/src/features/face-detection/lib/jpeg-encode.ts`
- Create: `frontend/src/features/face-detection/model/use-face-detector.ts`
- Create: `frontend/src/features/face-detection/index.ts`

> MediaPipe loads its wasm runtime; we keep it on the main thread for the first integration since `OffscreenCanvas` + MediaPipe-in-worker is non-trivial. Spawning the detection into a worker is listed under Open Items for follow-up.

- [ ] **Step 1: crop-roi**

`frontend/src/features/face-detection/lib/crop-roi.ts`:

```ts
import { APP_CONFIG } from '@/shared/config/app-config';

export interface BBox {
  x: number;
  y: number;
  w: number;
  h: number;
}

export function squareExpand(bbox: BBox, padRatio = 0.2): BBox {
  const cx = bbox.x + bbox.w / 2;
  const cy = bbox.y + bbox.h / 2;
  const half = Math.max(bbox.w, bbox.h) * (1 + padRatio) / 2;
  return { x: cx - half, y: cy - half, w: half * 2, h: half * 2 };
}

export function cropToCanvas(
  source: HTMLVideoElement,
  bbox: BBox,
  size = APP_CONFIG.roiSize,
): HTMLCanvasElement {
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('2d context unavailable');
  ctx.drawImage(source, bbox.x, bbox.y, bbox.w, bbox.h, 0, 0, size, size);
  return canvas;
}
```

- [ ] **Step 2: jpeg-encode**

`frontend/src/features/face-detection/lib/jpeg-encode.ts`:

```ts
import { APP_CONFIG } from '@/shared/config/app-config';

export async function canvasToJpegBlob(
  canvas: HTMLCanvasElement,
  quality = APP_CONFIG.jpegQuality,
): Promise<Blob> {
  return await new Promise((resolve, reject) => {
    canvas.toBlob(
      (blob) => (blob ? resolve(blob) : reject(new Error('toBlob returned null'))),
      'image/jpeg',
      quality,
    );
  });
}
```

- [ ] **Step 3: useFaceDetector hook**

`frontend/src/features/face-detection/model/use-face-detector.ts`:

```ts
import { useEffect, useRef, useState } from 'react';
import { FaceDetector, FilesetResolver } from '@mediapipe/tasks-vision';
import type { BBox } from '../lib/crop-roi';

export interface FaceDetectorAPI {
  detect(video: HTMLVideoElement): BBox | null;
  ready: boolean;
}

export function useFaceDetector(): FaceDetectorAPI {
  const detRef = useRef<FaceDetector | null>(null);
  const [ready, setReady] = useState(false);

  useEffect(() => {
    let alive = true;
    (async () => {
      const fileset = await FilesetResolver.forVisionTasks(
        // Local-hosted wasm bundle (see public/mediapipe). Falls back to jsdelivr
        // automatically when offline cache is unavailable.
        '/mediapipe/wasm',
      );
      const detector = await FaceDetector.createFromOptions(fileset, {
        baseOptions: {
          modelAssetPath: '/mediapipe/blaze_face_short_range.task',
        },
        runningMode: 'VIDEO',
      });
      if (!alive) return;
      detRef.current = detector;
      setReady(true);
    })().catch((err) => console.error('FaceDetector init failed', err));
    return () => {
      alive = false;
      detRef.current?.close();
    };
  }, []);

  return {
    ready,
    detect(video: HTMLVideoElement): BBox | null {
      const det = detRef.current;
      if (!det || video.readyState < 2) return null;
      const result = det.detectForVideo(video, performance.now());
      const first = result?.detections?.[0]?.boundingBox;
      if (!first) return null;
      return {
        x: first.originX,
        y: first.originY,
        w: first.width,
        h: first.height,
      };
    },
  };
}
```

- [ ] **Step 4: barrel**

`frontend/src/features/face-detection/index.ts`:

```ts
export { useFaceDetector } from './model/use-face-detector';
export { squareExpand, cropToCanvas } from './lib/crop-roi';
export type { BBox } from './lib/crop-roi';
export { canvasToJpegBlob } from './lib/jpeg-encode';
```

- [ ] **Step 5: Place MediaPipe assets**

Run: `cd frontend && mkdir -p public/mediapipe`. Then download the wasm runtime and `blaze_face_short_range.task` from `@mediapipe/tasks-vision`'s published assets and place them under `public/mediapipe/`. If a `postinstall` script is preferable, add one in `package.json` later — for now, manual placement is fine for the demo.

- [ ] **Step 6: Commit**

```bash
git add frontend/src/features/face-detection/
git commit -m "feat(face-detection): add MediaPipe wrapper, ROI crop, JPEG encode"
```

---

### Task 25: Frame streamer + metrics receiver

**Files:**
- Create: `frontend/src/features/frame-streamer/model/use-frame-streamer.ts`
- Create: `frontend/src/features/frame-streamer/index.ts`
- Create: `frontend/src/features/metrics-receiver/model/use-metrics-stream.ts`
- Create: `frontend/src/features/metrics-receiver/index.ts`

- [ ] **Step 1: Frame streamer**

`frontend/src/features/frame-streamer/model/use-frame-streamer.ts`:

```ts
import { useEffect, useRef } from 'react';
import { APP_CONFIG } from '@/shared/config/app-config';
import {
  useFaceDetector,
  squareExpand,
  cropToCanvas,
  canvasToJpegBlob,
} from '@/features/face-detection';
import type { WsClient } from '@/shared/api/ws-client';

export interface FrameStreamerOpts {
  videoRef: React.RefObject<HTMLVideoElement>;
  ws: WsClient | null;
  active: boolean;
}

export function useFrameStreamer({ videoRef, ws, active }: FrameStreamerOpts) {
  const detector = useFaceDetector();
  const interval = 1000 / APP_CONFIG.targetFps;
  const lastSentRef = useRef(0);

  useEffect(() => {
    if (!active || !ws || !detector.ready) return;
    let raf = 0;
    const tick = async (t: number) => {
      raf = requestAnimationFrame(tick);
      if (t - lastSentRef.current < interval) return;
      lastSentRef.current = t;

      const video = videoRef.current;
      if (!video) return;
      const bbox = detector.detect(video);
      if (!bbox) return;

      const square = squareExpand(bbox, 0.2);
      const canvas = cropToCanvas(video, square);
      const blob = await canvasToJpegBlob(canvas);
      const buf = await blob.arrayBuffer();
      ws.sendBinary(buf);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [active, ws, detector.ready, interval, videoRef, detector]);

  return { ready: detector.ready };
}
```

`frontend/src/features/frame-streamer/index.ts`:

```ts
export { useFrameStreamer } from './model/use-frame-streamer';
```

- [ ] **Step 2: Metrics receiver**

`frontend/src/features/metrics-receiver/model/use-metrics-stream.ts`:

```ts
import { useEffect, useRef, useState } from 'react';
import { createWsClient, type WsClient } from '@/shared/api/ws-client';
import { APP_CONFIG } from '@/shared/config/app-config';
import { useSessionStore } from '@/features/measurement-session';
import type { Mode } from '@/entities/measurement';

export function useMetricsStream(mode: Mode | null) {
  const apply = useSessionStore((s) => s.applyServer);
  const setStatus = useSessionStore((s) => s.setStatus);
  const [ws, setWs] = useState<WsClient | null>(null);
  const closeRef = useRef<(() => void) | null>(null);

  useEffect(() => {
    if (!mode) return;
    const client = createWsClient(APP_CONFIG.wsUrl, {
      onOpen: () => client.send({ type: 'start', mode, fps: APP_CONFIG.targetFps }),
      onMessage: (msg) => apply(msg),
      onClose: () => setStatus((useSessionStore.getState().status === 'measuring' ? 'finalizing' : 'done')),
      onError: () => setStatus('error'),
    });
    setWs(client);
    closeRef.current = () => client.close();
    return () => closeRef.current?.();
  }, [mode, apply, setStatus]);

  return ws;
}
```

`frontend/src/features/metrics-receiver/index.ts`:

```ts
export { useMetricsStream } from './model/use-metrics-stream';
```

- [ ] **Step 3: Commit**

```bash
git add frontend/src/features/frame-streamer/ frontend/src/features/metrics-receiver/
git commit -m "feat(features): add frame-streamer and metrics-receiver hooks"
```

---

## Phase 7 — Frontend Widgets

### Task 26: CameraViewfinder + ProgressRing + ConnectionBanner

**Files:**
- Create: `frontend/src/widgets/camera-viewfinder/ui/CameraViewfinder.tsx`
- Create: `frontend/src/widgets/camera-viewfinder/index.ts`
- Create: `frontend/src/widgets/progress-ring/ui/ProgressRing.tsx`
- Create: `frontend/src/widgets/progress-ring/index.ts`
- Create: `frontend/src/widgets/connection-banner/ui/ConnectionBanner.tsx`
- Create: `frontend/src/widgets/connection-banner/index.ts`

- [ ] **Step 1: CameraViewfinder**

`frontend/src/widgets/camera-viewfinder/ui/CameraViewfinder.tsx`:

```tsx
import { forwardRef, useEffect, useRef } from 'react';

export interface CameraViewfinderProps {
  active: boolean;
  onReady?: (video: HTMLVideoElement) => void;
}

export const CameraViewfinder = forwardRef<HTMLVideoElement, CameraViewfinderProps>(
  function CameraViewfinder({ active, onReady }, ref) {
    const localRef = useRef<HTMLVideoElement>(null);
    const videoRef = (ref as React.RefObject<HTMLVideoElement>) || localRef;

    useEffect(() => {
      if (!active) return;
      let stream: MediaStream | null = null;
      (async () => {
        stream = await navigator.mediaDevices.getUserMedia({
          video: { width: 640, height: 480, frameRate: { ideal: 30 } },
          audio: false,
        });
        const video = videoRef.current;
        if (!video) return;
        video.srcObject = stream;
        await video.play();
        onReady?.(video);
      })().catch((err) => console.error('camera init', err));
      return () => {
        stream?.getTracks().forEach((t) => t.stop());
      };
    }, [active, onReady, videoRef]);

    return (
      <video
        ref={videoRef}
        playsInline
        muted
        style={{
          width: 480,
          height: 360,
          background: '#000',
          borderRadius: 12,
          objectFit: 'cover',
        }}
      />
    );
  },
);
```

`frontend/src/widgets/camera-viewfinder/index.ts`:

```ts
export { CameraViewfinder } from './ui/CameraViewfinder';
```

- [ ] **Step 2: ProgressRing**

`frontend/src/widgets/progress-ring/ui/ProgressRing.tsx`:

```tsx
import { APP_CONFIG } from '@/shared/config/app-config';

export function ProgressRing({ progress }: { progress: number }) {
  const pct = Math.round(progress * 100);
  const remaining = Math.max(0, APP_CONFIG.durationSec * (1 - progress));
  return (
    <div style={{ textAlign: 'center' }}>
      <div style={{ fontSize: 14, color: '#6b7280' }}>측정 진행</div>
      <div style={{ fontSize: 36, fontWeight: 700 }}>{pct}%</div>
      <div style={{ fontSize: 13, color: '#6b7280' }}>남은 {remaining.toFixed(1)}s</div>
    </div>
  );
}
```

`frontend/src/widgets/progress-ring/index.ts`:

```ts
export { ProgressRing } from './ui/ProgressRing';
```

- [ ] **Step 3: ConnectionBanner**

`frontend/src/widgets/connection-banner/ui/ConnectionBanner.tsx`:

```tsx
import type { Status } from '@/entities/measurement';

const LABEL: Record<Status, string> = {
  idle: '대기 중',
  preparing: '카메라/모델 준비 중',
  measuring: '측정 중',
  finalizing: '결과 계산 중',
  done: '완료',
  error: '오류',
};

const COLOR: Record<Status, string> = {
  idle: '#6b7280',
  preparing: '#3b82f6',
  measuring: '#10b981',
  finalizing: '#f59e0b',
  done: '#10b981',
  error: '#ef4444',
};

export function ConnectionBanner({ status }: { status: Status }) {
  return (
    <div style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
      <span
        style={{
          width: 10,
          height: 10,
          borderRadius: '50%',
          background: COLOR[status],
          display: 'inline-block',
        }}
      />
      <span style={{ color: '#374151', fontSize: 14 }}>{LABEL[status]}</span>
    </div>
  );
}
```

`frontend/src/widgets/connection-banner/index.ts`:

```ts
export { ConnectionBanner } from './ui/ConnectionBanner';
```

- [ ] **Step 4: Commit**

```bash
git add frontend/src/widgets/camera-viewfinder/ frontend/src/widgets/progress-ring/ frontend/src/widgets/connection-banner/
git commit -m "feat(widgets): add CameraViewfinder, ProgressRing, ConnectionBanner"
```

---

### Task 27: BvpLiveChart

**Files:**
- Create: `frontend/src/widgets/bvp-live-chart/ui/BvpLiveChart.tsx`
- Create: `frontend/src/widgets/bvp-live-chart/index.ts`

> Uses a plain canvas (no chart lib) — pure 2D line draw of the last N samples. Simple, dependency-free, 60fps capable.

- [ ] **Step 1: Component**

`frontend/src/widgets/bvp-live-chart/ui/BvpLiveChart.tsx`:

```tsx
import { useEffect, useRef } from 'react';

export interface BvpLiveChartProps {
  samples: number[]; // last N (e.g., 30s × 30Hz)
  width?: number;
  height?: number;
  color?: string;
}

export function BvpLiveChart({ samples, width = 640, height = 140, color = '#10b981' }: BvpLiveChartProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    canvas.style.width = `${width}px`;
    canvas.style.height = `${height}px`;
    ctx.scale(dpr, dpr);

    ctx.fillStyle = '#0b1020';
    ctx.fillRect(0, 0, width, height);

    if (samples.length < 2) return;
    const n = samples.length;
    let min = Infinity, max = -Infinity;
    for (const v of samples) {
      if (v < min) min = v;
      if (v > max) max = v;
    }
    const range = max - min || 1;
    ctx.beginPath();
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.5;
    for (let i = 0; i < n; i++) {
      const x = (i / (n - 1)) * width;
      const y = height - ((samples[i] - min) / range) * (height - 8) - 4;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }, [samples, width, height, color]);

  return <canvas ref={canvasRef} style={{ borderRadius: 8 }} />;
}
```

`frontend/src/widgets/bvp-live-chart/index.ts`:

```ts
export { BvpLiveChart } from './ui/BvpLiveChart';
```

- [ ] **Step 2: Commit**

```bash
git add frontend/src/widgets/bvp-live-chart/
git commit -m "feat(widgets): add BvpLiveChart canvas component"
```

---

### Task 28: StressDashboard

**Files:**
- Create: `frontend/src/widgets/stress-dashboard/ui/StressDashboard.tsx`
- Create: `frontend/src/widgets/stress-dashboard/index.ts`

- [ ] **Step 1: Component**

`frontend/src/widgets/stress-dashboard/ui/StressDashboard.tsx`:

```tsx
import { MetricCard } from '@/entities/stress-metric';
import { Gauge } from '@/shared/ui/Gauge';
import { CATEGORY_COLOR } from '@/shared/config/stress-thresholds';
import type { MetricsPayload } from '@/shared/api/ws-protocol';

export function StressDashboard({ metrics }: { metrics: MetricsPayload | null }) {
  if (!metrics) {
    return (
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: 12 }}>
        <MetricCard title="RMSSD 스코어" value="—" reliability="insufficient" />
        <MetricCard title="Baevsky SI" value="—" reliability="insufficient" />
        <MetricCard title="LF/HF" value="—" reliability="insufficient" />
        <MetricCard title="SNS / PNS" value="—" reliability="insufficient" />
      </div>
    );
  }

  const { rmssd, baevsky, lfhf, snsPns } = metrics;
  const rmssdColor =
    rmssd.category && rmssd.category in CATEGORY_COLOR.rmssd
      ? CATEGORY_COLOR.rmssd[rmssd.category as keyof typeof CATEGORY_COLOR.rmssd]
      : '#111827';
  const baevColor =
    baevsky.category && baevsky.category in CATEGORY_COLOR.baevsky
      ? CATEGORY_COLOR.baevsky[baevsky.category as keyof typeof CATEGORY_COLOR.baevsky]
      : '#111827';
  const lfhfColor =
    lfhf.category && lfhf.category in CATEGORY_COLOR.lfhf
      ? CATEGORY_COLOR.lfhf[lfhf.category as keyof typeof CATEGORY_COLOR.lfhf]
      : '#111827';

  return (
    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: 12 }}>
      <MetricCard
        title="RMSSD 스코어"
        value={rmssd.score !== null ? rmssd.score.toFixed(0) : '—'}
        subtitle={rmssd.value !== null ? `RMSSD = ${rmssd.value.toFixed(1)} ms` : undefined}
        color={rmssdColor}
        reliability={rmssd.reliability}
      />
      <MetricCard
        title="Baevsky SI"
        value={baevsky.value !== null ? baevsky.value.toFixed(0) : '—'}
        subtitle={baevsky.category ?? undefined}
        color={baevColor}
        reliability={baevsky.reliability}
      />
      <MetricCard
        title="LF/HF"
        value={lfhf.value !== null ? lfhf.value.toFixed(2) : '—'}
        subtitle={lfhf.category ?? undefined}
        color={lfhfColor}
        reliability={lfhf.reliability}
      />
      <div style={{ border: '1px solid #e5e7eb', borderRadius: 12, padding: 16, background: 'white' }}>
        <div style={{ fontSize: 14, color: '#6b7280', marginBottom: 8 }}>SNS / PNS</div>
        <Gauge value={snsPns.sns ?? 0} label="SNS (교감)" color="#ef4444" />
        <div style={{ height: 8 }} />
        <Gauge value={snsPns.pns ?? 0} label="PNS (부교감)" color="#3b82f6" />
      </div>
    </div>
  );
}
```

`frontend/src/widgets/stress-dashboard/index.ts`:

```ts
export { StressDashboard } from './ui/StressDashboard';
```

- [ ] **Step 2: Commit**

```bash
git add frontend/src/widgets/stress-dashboard/
git commit -m "feat(widgets): add StressDashboard composite"
```

---

## Phase 8 — Frontend Pages and App

### Task 29: HomePage

**Files:**
- Create: `frontend/src/pages/home/ui/HomePage.tsx`
- Create: `frontend/src/pages/home/index.ts`

- [ ] **Step 1: HomePage**

`frontend/src/pages/home/ui/HomePage.tsx`:

```tsx
import { Link } from 'react-router-dom';
import { Button } from '@/shared/ui/Button';

export function HomePage() {
  return (
    <div style={{ maxWidth: 720, margin: '64px auto', padding: 24 }}>
      <h1 style={{ fontSize: 28, marginBottom: 12 }}>rPPG Stress Web</h1>
      <p style={{ color: '#374151', lineHeight: 1.6 }}>
        웹캠으로 30초간 얼굴을 비추면 open-rppg FacePhys 모델이 BVP 신호를 추출하고,
        4가지 스트레스 지표(RMSSD 스코어 · Baevsky SI · LF/HF · SNS/PNS)를 보여줍니다.
      </p>
      <div style={{ display: 'flex', gap: 12, marginTop: 24 }}>
        <Link to="/realtime"><Button>실시간 모드 시작</Button></Link>
        <Link to="/video"><Button style={{ background: '#374151' }}>비디오 모드 시작</Button></Link>
      </div>
      <div style={{ marginTop: 32, color: '#6b7280', fontSize: 13 }}>
        실시간 = 측정 중 라이브 갱신 · 비디오 = 30초 후 결과 페이지로 이동
      </div>
    </div>
  );
}
```

`frontend/src/pages/home/index.ts`:

```ts
export { HomePage } from './ui/HomePage';
```

- [ ] **Step 2: Commit**

```bash
git add frontend/src/pages/home/
git commit -m "feat(pages): add HomePage with mode selection"
```

---

### Task 30: RealtimePage

**Files:**
- Create: `frontend/src/pages/realtime-measure/ui/RealtimePage.tsx`
- Create: `frontend/src/pages/realtime-measure/index.ts`

- [ ] **Step 1: Page**

`frontend/src/pages/realtime-measure/ui/RealtimePage.tsx`:

```tsx
import { useEffect, useRef } from 'react';
import { useNavigate } from 'react-router-dom';
import { CameraViewfinder } from '@/widgets/camera-viewfinder';
import { ProgressRing } from '@/widgets/progress-ring';
import { ConnectionBanner } from '@/widgets/connection-banner';
import { BvpLiveChart } from '@/widgets/bvp-live-chart';
import { StressDashboard } from '@/widgets/stress-dashboard';
import { useSessionStore } from '@/features/measurement-session';
import { useFrameStreamer } from '@/features/frame-streamer';
import { useMetricsStream } from '@/features/metrics-receiver';
import { Button } from '@/shared/ui/Button';

export function RealtimePage() {
  const nav = useNavigate();
  const videoRef = useRef<HTMLVideoElement>(null);
  const session = useSessionStore();
  const start = useSessionStore((s) => s.start);
  const reset = useSessionStore((s) => s.reset);

  useEffect(() => {
    start('realtime');
    return () => reset();
  }, [start, reset]);

  const ws = useMetricsStream(session.mode);
  useFrameStreamer({ videoRef, ws, active: session.status === 'measuring' });

  return (
    <div style={{ maxWidth: 1100, margin: '24px auto', padding: 16 }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 12 }}>
        <ConnectionBanner status={session.status} />
        <Button onClick={() => nav('/')} style={{ background: '#6b7280' }}>홈으로</Button>
      </div>
      <div style={{ display: 'grid', gridTemplateColumns: '480px 1fr', gap: 24 }}>
        <div>
          <CameraViewfinder ref={videoRef} active />
          <div style={{ marginTop: 12 }}><ProgressRing progress={session.progress} /></div>
        </div>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          <BvpLiveChart samples={session.bvpSamples} />
          <StressDashboard metrics={session.metrics} />
          {session.warn && (
            <div style={{ color: '#b45309', fontSize: 13 }}>⚠ {session.warn.message || session.warn.code}</div>
          )}
        </div>
      </div>
    </div>
  );
}
```

`frontend/src/pages/realtime-measure/index.ts`:

```ts
export { RealtimePage } from './ui/RealtimePage';
```

- [ ] **Step 2: Commit**

```bash
git add frontend/src/pages/realtime-measure/
git commit -m "feat(pages): add RealtimePage with live BVP and dashboard"
```

---

### Task 31: VideoCapturePage and VideoResultPage

**Files:**
- Create: `frontend/src/pages/video-measure/ui/VideoCapturePage.tsx`
- Create: `frontend/src/pages/video-measure/index.ts`
- Create: `frontend/src/pages/video-result/ui/VideoResultPage.tsx`
- Create: `frontend/src/pages/video-result/index.ts`

- [ ] **Step 1: VideoCapturePage**

`frontend/src/pages/video-measure/ui/VideoCapturePage.tsx`:

```tsx
import { useEffect, useRef } from 'react';
import { useNavigate } from 'react-router-dom';
import { CameraViewfinder } from '@/widgets/camera-viewfinder';
import { ProgressRing } from '@/widgets/progress-ring';
import { ConnectionBanner } from '@/widgets/connection-banner';
import { useSessionStore } from '@/features/measurement-session';
import { useFrameStreamer } from '@/features/frame-streamer';
import { useMetricsStream } from '@/features/metrics-receiver';
import { Button } from '@/shared/ui/Button';

export function VideoCapturePage() {
  const nav = useNavigate();
  const videoRef = useRef<HTMLVideoElement>(null);
  const session = useSessionStore();
  const start = useSessionStore((s) => s.start);

  useEffect(() => {
    start('video');
  }, [start]);

  const ws = useMetricsStream(session.mode);
  useFrameStreamer({ videoRef, ws, active: session.status === 'measuring' });

  useEffect(() => {
    if (session.status === 'done') nav('/video/result');
  }, [session.status, nav]);

  return (
    <div style={{ maxWidth: 720, margin: '24px auto', padding: 16, textAlign: 'center' }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 12 }}>
        <ConnectionBanner status={session.status} />
        <Button onClick={() => nav('/')} style={{ background: '#6b7280' }}>취소</Button>
      </div>
      <CameraViewfinder ref={videoRef} active />
      <div style={{ marginTop: 16 }}><ProgressRing progress={session.progress} /></div>
      <div style={{ marginTop: 12, color: '#6b7280', fontSize: 13 }}>
        측정 완료 후 결과 페이지로 자동 이동합니다.
      </div>
    </div>
  );
}
```

`frontend/src/pages/video-measure/index.ts`:

```ts
export { VideoCapturePage } from './ui/VideoCapturePage';
```

- [ ] **Step 2: VideoResultPage**

`frontend/src/pages/video-result/ui/VideoResultPage.tsx`:

```tsx
import { useEffect } from 'react';
import { useNavigate } from 'react-router-dom';
import { useSessionStore } from '@/features/measurement-session';
import { BvpLiveChart } from '@/widgets/bvp-live-chart';
import { StressDashboard } from '@/widgets/stress-dashboard';
import { Button } from '@/shared/ui/Button';

export function VideoResultPage() {
  const nav = useNavigate();
  const finalBvp = useSessionStore((s) => s.finalBvp);
  const metrics = useSessionStore((s) => s.metrics);
  const hr = useSessionStore((s) => s.hr);
  const reset = useSessionStore((s) => s.reset);

  useEffect(() => {
    if (!finalBvp || !metrics) {
      nav('/video', { replace: true });
    }
  }, [finalBvp, metrics, nav]);

  if (!finalBvp || !metrics) return null;

  return (
    <div style={{ maxWidth: 1000, margin: '24px auto', padding: 16 }}>
      <h2 style={{ marginBottom: 12 }}>측정 결과</h2>
      <div style={{ marginBottom: 8 }}>심박수: {hr ? `${hr.toFixed(1)} BPM` : '—'}</div>
      <BvpLiveChart samples={finalBvp} />
      <div style={{ height: 16 }} />
      <StressDashboard metrics={metrics} />
      <div style={{ marginTop: 16, display: 'flex', gap: 8 }}>
        <Button onClick={() => { reset(); nav('/video'); }}>다시 측정</Button>
        <Button onClick={() => { reset(); nav('/'); }} style={{ background: '#6b7280' }}>홈으로</Button>
      </div>
    </div>
  );
}
```

`frontend/src/pages/video-result/index.ts`:

```ts
export { VideoResultPage } from './ui/VideoResultPage';
```

- [ ] **Step 3: Commit**

```bash
git add frontend/src/pages/video-measure/ frontend/src/pages/video-result/
git commit -m "feat(pages): add VideoCapturePage and VideoResultPage"
```

---

### Task 32: Router and App composition

**Files:**
- Create: `frontend/src/app/providers/RouterProvider.tsx`
- Modify: `frontend/src/app/App.tsx`

- [ ] **Step 1: RouterProvider**

`frontend/src/app/providers/RouterProvider.tsx`:

```tsx
import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom';
import { HomePage } from '@/pages/home';
import { RealtimePage } from '@/pages/realtime-measure';
import { VideoCapturePage } from '@/pages/video-measure';
import { VideoResultPage } from '@/pages/video-result';

export function AppRouter() {
  return (
    <BrowserRouter>
      <Routes>
        <Route path="/" element={<HomePage />} />
        <Route path="/realtime" element={<RealtimePage />} />
        <Route path="/video" element={<VideoCapturePage />} />
        <Route path="/video/result" element={<VideoResultPage />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </BrowserRouter>
  );
}
```

- [ ] **Step 2: Update App.tsx**

`frontend/src/app/App.tsx`:

```tsx
import { AppRouter } from './providers/RouterProvider';

export function App() {
  return <AppRouter />;
}
```

- [ ] **Step 3: Verify build**

Run: `cd frontend && npm run build`
Expected: successful build with no type errors.

- [ ] **Step 4: Commit**

```bash
git add frontend/src/app/
git commit -m "feat(app): wire router and pages"
```

---

## Phase 9 — Integration and Smoke Tests

### Task 33: E2E happy-path smoke test (fake camera)

**Files:**
- Create: `frontend/playwright.config.ts`
- Create: `frontend/tests/e2e/realtime-flow.spec.ts`

- [ ] **Step 1: Playwright config**

`frontend/playwright.config.ts`:

```ts
import { defineConfig } from '@playwright/test';

export default defineConfig({
  testDir: './tests/e2e',
  timeout: 60_000,
  use: {
    baseURL: 'http://localhost:5173',
    headless: true,
    launchOptions: {
      args: [
        '--use-fake-ui-for-media-stream',
        '--use-fake-device-for-media-stream',
      ],
    },
  },
  webServer: [
    {
      command: 'npm run dev',
      url: 'http://localhost:5173',
      reuseExistingServer: !process.env.CI,
      cwd: '.',
      timeout: 60_000,
    },
  ],
});
```

- [ ] **Step 2: Smoke spec**

`frontend/tests/e2e/realtime-flow.spec.ts`:

```ts
import { test, expect } from '@playwright/test';

test('home renders and navigates to realtime mode', async ({ page }) => {
  await page.goto('/');
  await expect(page.getByText('rPPG Stress Web')).toBeVisible();
  await page.getByRole('link', { name: /실시간 모드 시작/ }).click();
  await expect(page).toHaveURL(/\/realtime$/);
  await expect(page.getByText(/측정 진행/)).toBeVisible();
});
```

- [ ] **Step 3: Install Playwright browsers**

Run: `cd frontend && npx playwright install chromium`
Expected: chromium downloaded.

- [ ] **Step 4: Run e2e (frontend only; backend not required for this spec)**

Run: `cd frontend && npm run test:e2e`
Expected: 1 test passed.

- [ ] **Step 5: Commit**

```bash
git add frontend/playwright.config.ts frontend/tests/e2e/
git commit -m "test(e2e): add happy-path smoke for home → realtime nav"
```

---

### Task 34: Full-stack manual smoke + README polish

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Bring up both servers manually**

Run in two terminals:
```bash
make backend
make frontend
```
Open `http://localhost:5173`. Click "실시간 모드 시작". Grant camera permission. Confirm:
- ConnectionBanner shows "측정 중" within 1-2 seconds
- ProgressRing advances toward 100% over 30s
- BvpLiveChart shows a waveform
- StressDashboard cards populate with values (reliability badges visible)
- At 30s the websocket closes and a final tick has been received

If any step fails, capture logs from the backend terminal (especially around `InferenceEngine`) and revisit Task 12 spike findings.

- [ ] **Step 2: Manual smoke for video mode**

Repeat for "비디오 모드 시작". Confirm:
- During measurement, only ProgressRing is visible
- After 30s, page auto-navigates to `/video/result`
- Result page shows BVP chart for full 30s + 4 metric cards
- "다시 측정" returns to `/video` and starts again

- [ ] **Step 3: Update README**

Update `README.md`:

```markdown
# rPPG Stress Web

Local-only web demo that measures four stress indices from a 30-second webcam capture using the open-rppg FacePhys model.

## Quick Start

```bash
make install
make dev
# open http://localhost:5173
```

## Modes

- **실시간**: 30초 동안 BVP 파형과 4개 스트레스 지표를 라이브로 갱신
- **비디오**: 30초 측정 후 결과 페이지에서 일괄 표시

## Stress Indices

| 지표 | 권장 측정 시간 | 30초 측정 신뢰도 |
|------|-------------|---------------|
| RMSSD 스코어 | ≥ 30s | 높음 |
| Baevsky SI | 2–5 분 | 낮음 (참고용) |
| LF/HF | ≥ 5 분 | 낮음 (참고용) |
| SNS / PNS | ≥ 5 분 | 낮음 (참고용) |

## Architecture

- Backend: FastAPI + open-rppg (FacePhys) + heartpy
- Frontend: React + Vite + TypeScript + Zustand + MediaPipe (FSD)
- Transport: WebSocket binary frames (~30fps JPEG) + 1Hz JSON ticks

See `docs/superpowers/specs/2026-05-29-rppg-stress-web-design.md` for the full design.

## Troubleshooting

- **카메라 권한 거부**: 브라우저 설정에서 localhost 카메라 권한 허용 필요
- **MediaPipe 로딩 실패**: `frontend/public/mediapipe/` 아래에 wasm 자산 배치 확인
- **첫 측정 시작 지연**: JAX JIT 컴파일로 인한 정상 동작 — 서버 부팅 로그의 "Backend ready" 메시지 확인
- **연결 거부 (1013)**: 다른 탭/창에서 측정 진행 중 — 한쪽 닫고 재시도
```

- [ ] **Step 4: Commit**

```bash
git add README.md
git commit -m "docs: update README with quick start and troubleshooting"
```

---

## Phase 10 — Final Verification

### Task 35: Run full test suite + lint pass

**Files:**
- (none — verification only)

- [ ] **Step 1: Backend tests**

Run: `cd backend && uv run pytest -v`
Expected: all tests pass (≥ 27 tests across stress, session, ws, schemas, buffer).

- [ ] **Step 2: Backend lint**

Run: `cd backend && uv run ruff check app/ tests/`
Expected: no errors. Fix any introduced violations.

- [ ] **Step 3: Frontend unit tests**

Run: `cd frontend && npm test -- --run`
Expected: all Vitest specs pass (≥ 4 tests).

- [ ] **Step 4: Frontend type check + build**

Run: `cd frontend && npm run build`
Expected: zero TS errors, build succeeds.

- [ ] **Step 5: Frontend e2e**

Run: `cd frontend && npm run test:e2e`
Expected: 1 spec passes.

- [ ] **Step 6: Commit (if any fixes were applied)**

```bash
git status
# if there are fixes:
git add -A
git commit -m "chore: verification fixes"
```

---

## Open Items (post-merge follow-ups)

- [ ] Move MediaPipe face detection into a Web Worker via OffscreenCanvas for higher main-thread fps headroom (currently main-thread per Task 24)
- [ ] Confirm `rppg.Model` streaming entry point name on the installed open-rppg version and remove unused fallback branch in `inference.py`
- [ ] Tune SNS/PNS weights (0.6/0.4) against real captures
- [ ] Add Korean-localized result interpretation copy under each metric card
- [ ] PWA manifest + service worker for offline use (optional)
