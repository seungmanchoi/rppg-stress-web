# 종합 스트레스 점수 (Composite Stress Score) 설계

**Status:** Approved (2026-05-29)
**Scope:** rppg-stress-web — 기존 4개 HRV 지표(RMSSD, Baevsky SI, LF/HF, SNS/PNS)를 종합한 단일 스트레스 점수 산출 및 표시.

## 목표

측정 종료 후 사용자가 "내 스트레스가 어느 정도인가"를 한눈에 파악할 수 있도록, 4개 지표를 신뢰도 가중 평균한 0-100 종합 점수를 산출하고 결과/실시간 화면 상단에 표시한다.

## 동기

- 현재 결과 페이지는 4개 지표 카드만 나열되어 있어 비전문 사용자가 "전체적으로 어떤지" 즉시 판단하기 어렵다.
- 30초 측정에서는 지표마다 신뢰도가 달라(RMSSD=high, LF/HF·SNS-PNS=low, Baevsky=low 최대) 단순 산술평균은 부정확하다.
- 신뢰도를 가중치로 사용하면 짧은 측정에서도 신뢰할 만한 지표(RMSSD)가 우세하게 반영되고, 측정이 길어질수록 다른 지표가 자연스럽게 영향력을 키운다.

---

## 1. 알고리즘

### 1-1. 정규화 (각 지표 → 0-100 스트레스 스코어, 높을수록 스트레스↑)

| 지표 | 정규화 |
|---|---|
| **RMSSD** | `rmssd.score` 그대로 (이미 0-100 로그스케일) |
| **Baevsky SI** | `clip((log(SI) - log(50)) / (log(900) - log(50)) * 100, 0, 100)` — SI 50↓=0, SI 900↑=100. SI ≤ 0이면 `max(SI, 1)`로 클램프. |
| **LF/HF** | `clip((log(ratio) - log(0.5)) / (log(5) - log(0.5)) * 100, 0, 100)` — 0.5↓=0, 5↑=100. ratio ≤ 0이면 동일 클램프. |
| **SNS/PNS** | `clip((sns - pns + 1) / 2 * 100, 0, 100)` — SNS=1·PNS=0이면 100, 균형이면 50 |

### 1-2. 신뢰도 가중치

```python
WEIGHT = {"high": 1.0, "medium": 0.7, "low": 0.4, "insufficient": 0.0}
```

### 1-3. 가중 평균

```python
weights = [WEIGHT[m.reliability] for m in metrics]
scores  = [normalize(m) for m in metrics]
total_w = sum(weights)
score   = sum(w * s for w, s in zip(weights, scores)) / total_w if total_w > 0 else None
```

- 정규화 입력이 None인 지표는 가중치 0으로 처리 (자연스럽게 제외)
- `total_w == 0` (모두 insufficient 또는 None) → `score = None`

### 1-4. 카테고리 (5단계)

| 점수 | 카테고리 | 색상 |
|---|---|---|
| 0-19 | `very_calm` (매우 낮음) | `#10b981` |
| 20-39 | `calm` (낮음) | `#84cc16` |
| 40-59 | `normal` (보통) | `#f59e0b` |
| 60-79 | `elevated` (높음) | `#f97316` |
| 80-100 | `high` (매우 높음) | `#ef4444` |

경계 규칙: `< 20` → very_calm, `< 40` → calm, …, 그 외 high.

### 1-5. 종합 신뢰도

`max_weight = 4 * 1.0 = 4.0`, `ratio = total_w / max_weight`:

- `ratio >= 0.7` → `high`
- `ratio >= 0.5` → `medium`
- `ratio >= 0.25` → `low`
- `ratio < 0.25` → `insufficient` (점수 미표시)

---

## 2. 아키텍처

### 2-1. 파일 구성

**Backend**
- 신규 `backend/app/stress/composite.py` — `compute_composite(bundle: StressBundle) -> CompositeMetric` 순수 함수
- 수정 `backend/app/stress/types.py` — `CompositeMetric` 데이터클래스 추가, `StressBundle.composite` 필드 추가
- 수정 `backend/app/stress/aggregator.py` — `aggregate()` 끝에서 `compute_composite()` 호출
- 수정 `backend/app/api/ws.py` 또는 직렬화 레이어 — `composite`를 payload에 포함 (camelCase 별칭)
- 신규 `backend/tests/test_composite.py`

**Frontend**
- 수정 `frontend/src/shared/api/ws-protocol.ts` — `CompositeSnapshot`, `MetricsPayload.composite` 추가
- 수정 `frontend/src/shared/config/stress-thresholds.ts` — `COMPOSITE_CATEGORY_COLOR` 추가
- 신규 `frontend/src/entities/stress-metric/ui/CompositeHeroCard.tsx`
- 수정 `frontend/src/widgets/stress-dashboard/ui/StressDashboard.tsx` — 상단에 `CompositeHeroCard` 렌더
- 신규 `frontend/tests/unit/composite-hero-card.test.tsx`

### 2-2. 데이터 흐름

```
aggregate(bvp, sr, elapsed, sqi_mean)
  ├─ 4개 지표 계산 (기존)
  └─ compute_composite(bundle) → CompositeMetric
                                    │
                                    ▼
StressBundle.composite ─► WS tick/final payload (composite 필드 포함)
                                    │
                                    ▼
MetricsPayload.composite ─► StressDashboard (realtime + result 양쪽)
                                    │
                                    ▼
                         CompositeHeroCard (상단)
```

### 2-3. 타입 정의

**Python (`backend/app/stress/types.py`):**

```python
CompositeCategory = Literal["very_calm", "calm", "normal", "elevated", "high"]

@dataclass
class CompositeMetric:
    score: Optional[float] = None              # 0..100
    category: Optional[CompositeCategory] = None
    reliability: Reliability = "insufficient"

@dataclass
class StressBundle:
    rmssd: RmssdMetric = field(default_factory=RmssdMetric)
    baevsky: BaevskyMetric = field(default_factory=BaevskyMetric)
    lfhf: LfhfMetric = field(default_factory=LfhfMetric)
    sns_pns: SnsPnsMetric = field(default_factory=SnsPnsMetric)
    composite: CompositeMetric = field(default_factory=CompositeMetric)
    elapsed_s: float = 0.0
    sqi_mean: float = 0.0
    hr: Optional[float] = None
```

**TypeScript (`frontend/src/shared/api/ws-protocol.ts`):**

```ts
export type CompositeCategory = 'very_calm' | 'calm' | 'normal' | 'elevated' | 'high';

export interface CompositeSnapshot {
  score: number | null;
  category: CompositeCategory | null;
  reliability: Reliability;
}

export interface MetricsPayload {
  rmssd: RmssdSnapshot;
  baevsky: BaevskySnapshot;
  lfhf: LfhfSnapshot;
  snsPns: SnsPnsSnapshot;
  composite: CompositeSnapshot;
}
```

### 2-4. 컴포넌트 책임

- **`compute_composite`** — 순수 함수. `StressBundle` 입력, `CompositeMetric` 출력. 외부 상태/IO 없음. 정규화 임계값은 모듈 상수.
- **`CompositeHeroCard`** — 3개 prop(`score`, `category`, `reliability`)만 받음. 카테고리별 색상으로 큰 숫자 + 카테고리 한글 라벨 + 신뢰도 배지. score가 null이면 회색 "데이터 부족" 상태.
- **`StressDashboard`** — `metrics.composite`가 있으면 상단에 `CompositeHeroCard`, 그 아래에 기존 4장 카드 그리드. realtime/result 페이지 양쪽에서 그대로 재사용.

### 2-5. 직렬화

기존 metrics가 어떻게 camelCase로 직렬화되는지 따라 동일 패턴 사용. `sns_pns` → `snsPns` 변환이 작동 중이므로 `composite`는 그대로 통과.

---

## 3. 에러 처리·엣지케이스

| 상황 | 동작 |
|---|---|
| 모든 지표 `insufficient` 또는 None | `score=None`, `category=None`, `reliability="insufficient"` → 카드 회색 "데이터 부족" |
| 일부 지표만 `insufficient` | weight 0으로 자연 제외, 나머지로 정규평균 |
| 정규화 입력이 None (예: Baevsky SI 계산 실패) | 해당 지표 weight 0 |
| Baevsky SI ≤ 0 또는 LF/HF ≤ 0 | `max(value, 1.0)`로 클램프 후 log |
| `total_w == 0` | `score=None`, `category=None`, `reliability="insufficient"` |
| 점수가 정확히 경계값 (예: 20.0) | `< 20`은 very_calm, `>= 20`은 calm. `>= 80`은 high. |

---

## 4. 테스트

### 4-1. 백엔드 단위 테스트 (`test_composite.py`)

**정규화:**
- `test_normalize_rmssd_passthrough` — RMSSD score 그대로
- `test_normalize_baevsky_logmap` — SI=50→0, SI=900→100, SI=200 → 약 50 부근
- `test_normalize_baevsky_clamps_nonpositive` — SI ≤ 0이면 1로 클램프 후 log
- `test_normalize_lfhf_logmap` — 0.5/5 경계 검증, ratio ≤ 0도 클램프
- `test_normalize_snspns_diff` — SNS=1·PNS=0→100, 둘 다 0.5→50, SNS=0·PNS=1→0
- `test_normalize_handles_none` — None 입력 시 None 반환

**가중치 + 평균:**
- `test_weighted_average_all_high` — 동일 신뢰도면 산술평균과 동일
- `test_weighted_average_mixed_reliability` — RMSSD=high(1.0), 나머지=low(0.4) → RMSSD ≈ 38% 영향
- `test_partial_insufficient_excludes` — Baevsky insufficient, 나머지 high → Baevsky 영향 0

**카테고리:**
- `test_category_boundaries` — 19.99→very_calm, 20.0→calm, 39.99→calm, 40.0→normal, 59.99→normal, 60.0→elevated, 79.99→elevated, 80.0→high

**종합 신뢰도:**
- `test_composite_reliability_high` — 가중치 비율 ≥0.7 → high (예: 모두 high)
- `test_composite_reliability_medium` — 비율 0.5~0.7 (예: RMSSD high + 나머지 medium)
- `test_composite_reliability_low` — 비율 0.25~0.5 (예: RMSSD high + 나머지 insufficient)
- `test_composite_reliability_insufficient_returns_null_score` — 비율 <0.25 → score=None

**통합:**
- `test_aggregator_includes_composite` — `aggregate()`가 `composite` 필드를 채워서 반환

### 4-2. 프론트엔드 단위 테스트 (`composite-hero-card.test.tsx`)

- `renders score and category label when composite is present`
- `renders "측정 중..." when score is null`
- `applies category color to the score display`
- `shows reliability badge`

### 4-3. E2E

- 기존 Playwright 시나리오 그대로 통과 (히어로카드는 상단 추가만, 4장 카드는 유지)
- 신규 검증 1개: 결과 페이지에 "종합 스트레스 점수" 텍스트가 보이고 0-100 범위 숫자가 표시됨

---

## 5. 마이그레이션·하위호환

- `StressBundle.composite`의 기본값을 `field(default_factory=CompositeMetric)`로 둬서 기존 `all_null()` 호출 코드는 무수정 통과
- TS 측 `MetricsPayload.composite`는 필수 필드로 추가 — 기존 컴포넌트는 이를 사용하지 않으므로 빌드 오류 없음
- 백엔드 → 프론트 직렬화는 기존 camelCase 별칭 패턴 그대로 (`sns_pns` → `snsPns`가 동작 중이므로 `composite`도 통과)

---

## 6. 비목표 (Out of Scope)

- 사용자 개인별 baseline 학습/적응형 임계값 (향후 검토)
- 종합 점수 히스토리·트렌드 그래프
- 종합 점수를 기반으로 한 알람/푸시
- 임계값을 사용자가 직접 조정하는 UI

이번 작업은 단일 측정 세션의 종합 점수 산출·표시까지만 다룬다.
