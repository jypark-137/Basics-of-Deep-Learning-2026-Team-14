# NuWa OFP 개선안 A: LS 목적함수 기반 label-free 뉴런 선택

> 작성: 서준교 · 2026-11-26 (2026-11-27 갱신: 4.4–4.6절, 요약 6–8, 5–6절, 4.5절 MSE 비교)
> 모델: ViTPose-B (`ViTPose_base_ap10k_256x192.py`), AP-10K split 1
> 환경: Windows, RTX 4050 Laptop (sm_89), torch 1.11.0+cu113, mmcv-full 1.4.8, TF32 off

## 0. 요약

1. **재현:** 박재영 님의 말 실험(baseline 85.06 / anchor 87.02 / NuWa 84.67)을 다른 GPU에서 그대로 재현했습니다. 선택된 뉴런은 12개 block 모두 동일했고, 가중치 최대 차이는 8.2×10⁻⁶입니다.
2. **말 val은 약 2pt 차이를 판별할 수 없습니다.** 평가 개체가 30개뿐이고, AP 차이의 대부분이 이미지 한 장(29917)의 OKS-NMS 삭제에서 나옵니다. 모든 비교의 95% CI가 0을 포함합니다. anchor의 87.02에는 checkpoint 선택에 따른 낙관 편향(약 +1.8pt)도 들어 있습니다.
3. **개선안 A:** OFP의 FC2 보정 목적함수(최소제곱)에서 직접 유도한 뉴런 점수(A3, OBS 형태)를 구현했습니다. label과 역전파가 필요 없습니다.
4. **개(SKP 없음, MAC −40%, 동일 구조) test split:** NuWa 활성값 선택 대비 **AP +5.62 (95% CI +3.31 ~ +7.92)**, OKS +0.039입니다. OFP로 생긴 손실의 약 43–50%를 회복합니다. val에서도 같은 방향이었습니다(+8.94).
5. **말에서는 효과가 감지되지 않았습니다.** 층별 보정 오차는 약 3배 줄었지만, OKS 차이는 −0.0055 (CI −0.016 ~ +0.006)입니다.
6. **보정 seed에 강건합니다.** 개 val에서 seed 3개(42/1/2)에 걸쳐 ΔAP **+9.06 ± 0.61**, ΔOKS **+0.0491 ± 0.0003**입니다. 불확실성의 대부분은 보정 표본이 아니라 평가 표본(110개체)에서 옵니다.
7. **greedy 갱신(A4)은 추가 이득이 감지되지 않습니다.** A3 대비 ΔAP +0.60 [−1.39, +2.50]이므로 비용이 작은 A3를 주 방법으로 채택합니다. 보정 후 MSE도 block 0(4.0배)을 제외하면 3–16%만 더 줄어, A3가 이미 greedy 해에 가깝습니다.
8. **남은 손실의 약 69%는 MLP 쪽입니다.** A3 적용 후 baseline 대비 남은 6.11pt 중 attention SVD(MAC −11%)가 1.90pt, MLP 제거와 보정(추가 MAC −29%p)이 4.21pt입니다. MAC 1%p당 AP 손실은 attention 0.17, MLP(A3) 0.14, MLP(NuWa) 0.45입니다.

---

## 1. 재현 검증 (Step 0)

박재영 님의 `horse_base` anchor를 받아, 노트북에서 단독 `prune`과 `compare`로 OFP를 다시 실행했습니다.

| 항목 | 박재영 님 (RTX 3070 Ti) | 재현 (RTX 4050) |
|---|---:|---:|
| baseline / anchor / NuWa AP | 85.06 / 87.02 / 84.67 | 85.06 / 87.02 / 84.67 |
| 보정 crop 인덱스, attention 차원 | — | 동일 |
| MLP 선택 뉴런 (12 block) | — | 1552/1552 전부 동일 |
| 가중치 최대 절대 차이 | — | 8.2×10⁻⁶ (CPU LS의 float32 잡음) |

**함의:** 파이프라인은 GPU 세대와 실행 경로(`derive` 내부 또는 단독 `prune`)에 관계없이 결정적입니다. 따라서 같은 조건에서 나온 다른 결과(예: Activation + 기존 보정 83.72)는 보정 데이터나 crop 처리 변경에서 비롯된 것입니다.

**발견한 버그:** `nuwa/method/nuwa.py`의 `derive`가 anchor 단계를 호출할 때 `--checkpoint`를 넘기지 않습니다. 그래서 기본 경로(`checkpoints/split_base/ap10k.pth`)가 없으면 실패합니다. anchor 단계의 `command` 목록에 `"--checkpoint", str(base),`를 추가하면 해결됩니다. **main 반영을 요청합니다.**

---

## 2. 말 val 평가의 신뢰도 분석

평가기를 NumPy로 재구현했습니다(`ap10k_eval.py`). 보고된 AP 14개(compare 3개 + SKP 11개 시점)를 기계 정밀도로 재현합니다.

### 2.1 AP 차이의 원천: image 29917

이 이미지에는 말 네 마리가 두 쌍으로 겹쳐 있습니다(7253/7254, 7255/7256). 가려진 말의 crop에서 모델이 **옆 말의 자세**를 예측합니다. 예를 들어 baseline이 7253 crop에서 낸 예측은 정답 7253과의 OKS가 0.65, 옆 말 7254와의 OKS가 0.94입니다. 그러면 OKS-NMS(임계값 0.9)가 중복으로 보고 예측 하나를 삭제하고, 해당 GT는 놓친 것으로 처리됩니다.

| 모델 | 공식 AP | 29917 제외 | NMS 없는 AP | 평균 own-crop OKS | NMS 삭제 |
|---|---:|---:|---:|---:|---|
| baseline | 85.06 | 91.43 | 85.60 | 0.9098 | 7253, 7255 |
| skp_anchor | 87.02 | 91.84 | 88.30 | 0.9169 | 7253 |
| NuWa | 84.67 | 90.53 | 86.94 | 0.9186 | 7253, 7255 |

*own-crop OKS: 각 GT의 crop에서 나온 예측과 그 GT 사이의 OKS. NMS와 매칭 순서에 영향받지 않는 자세 품질 지표입니다.*

anchor가 baseline보다 높은 +1.96은 300개 (인스턴스, 임계값) 쌍 중 7쌍의 차이이고, 그 대부분이 29917에서 나옵니다. NuWa는 NMS가 없으면 baseline보다 오히려 높습니다.

### 2.2 신뢰구간 (이미지 단위 paired bootstrap, B=20,000)

| 비교 | ΔAP | 95% CI |
|---|---:|---|
| anchor − baseline | +1.96 | [−1.30, +6.01] |
| NuWa − baseline | −0.39 | [−4.67, +3.59] |
| NuWa − anchor | −2.35 | [−6.21, +2.06] |

이미지가 20장뿐이라 percentile bootstrap은 실제 불확실성을 **과소평가**하는 경향이 있습니다.

### 2.3 SKP checkpoint 선택 편향

SKP는 10,000 step 중 1,000 step마다 val AP를 재고, 최고값(step 8000, 87.02)을 anchor로 선택합니다. 인접 step은 85.4–85.7입니다. val을 반으로 나눠 한쪽에서 최고 step을 고르고 다른 쪽에서 평가하는 실험을 5,000번 반복했습니다.

- 고른 절반에서 잰 이득(step 0 대비): **+2.33**
- 다른 절반에서 잰 이득: **+0.49** (95% 구간 [−1.80, +3.92])
- 낙관 편향: 약 **+1.8pt**

### 2.4 팀 목표에 대한 제안

"말 val에서 87.02 초과"는 선택된 최댓값을 잡음이 큰 집합에서 넘는 것이라 **검증 가능한 목표가 아닙니다**. 대신 다음을 제안합니다.

- (a) 고정된 MAC 예산에서 **ΔOFP = AP(OFP) − AP(anchor)** 를 개선 지표로 사용합니다.
- (b) 판정은 **표본이 큰 종(예: 개)의 test split**과 bootstrap CI로 합니다.
- (c) 공식 AP와 함께 **own-crop OKS**를 보고합니다.

---

## 3. 방법: 개선안 A (LS 목적함수 기반 ranking)

### 3.1 동기

OFP는 block마다 남길 뉴런 집합 $J$를 고른 뒤, FC2를 최소제곱으로 다시 맞춥니다.

$$
\min_B \lVert H_J B^\top - H W_2^\top \rVert_F^2
$$

여기서 $H$는 GELU 이후 보정 특징(128 crop × 192 token = 24,576행), $W_2$는 FC2 가중치입니다. 그런데 NuWa의 뉴런 점수 $\sum_i \lvert \sum_t h_{itj} \rvert$는 **FC2 가중치의 크기와 뉴런 간 상관을 전혀 반영하지 않습니다**. 즉 OFP가 스스로 최적화하는 목적함수와 어긋난 기준으로 뉴런을 고르고 있습니다.

### 3.2 점수 정의

$S = H^\top H$, $w_j$를 $W_2$의 $j$번째 열이라 하면, 뉴런 $j$를 제거하고 나머지로 최적 보정했을 때 증가하는 오차는 정확히 다음과 같습니다(OBS, 선형층의 경우).

$$
s_j^{\text{(A3)}} = \frac{\lVert w_j \rVert^2}{[S^{-1}]_{jj}}
$$

점수가 작은 뉴런부터 제거합니다. 실제 `pinv` 보정의 특이값 절단과 맞추기 위해 $S + \delta\,\lambda_{\max} I$로 감쇠하며, $\delta = (\text{rcond})^2$, $\text{rcond} = \max(N, D)\cdot\varepsilon_{32}$입니다.

같은 모듈에 다른 변형도 구현해 두었습니다: $\lvert\mu\rvert$, $E\lvert h\rvert$, 분산 2종, 2차 모멘트 $E[h^2]=\mu^2+\sigma^2$ (A1), 보정 없는 제거 오차 $E[h_j^2]\lVert w_j\rVert^2$ (A2), greedy OBS 제거 (A4), 그리고 두 점수의 rank blend.

### 3.3 검증

- **무차별 대입:** A2, A3, A4의 닫힌 형태가 뉴런을 실제로 빼고 LS를 다시 푼 오차와 일치합니다. A4는 greedy 제거 순서까지 같습니다. 단위 테스트 16개가 통과합니다.
- **실제 데이터에서의 예측 정확도:** NuWa 선택에 대한 예측 오차가 실제 `pinv` 보정 오차와 12개 block 모두 **0.8–6.8% 이내**로 일치합니다.
- **말 실측:** A3 선택이 실제 보정 후 MSE를 block별로 **2.66–5.49배** 줄였습니다(예측 2.53–5.58배).

---

## 4. 결과

모든 비교에서 구조는 동일합니다(52.51M params, 11.105 GMACs, MAC −40.05%). 보정 crop 128개, seed 42.

### 4.1 개: SKP 없이 원본 checkpoint에서 OFP (`--base-checkpoint`)

| split | 지표 | baseline | NuWa (활성값) | **A3 (obs)** | A3 − NuWa (95% CI) |
|---|---|---:|---:|---:|---|
| val (110) | AP | 80.36 | 65.31 | **74.25** | **+8.94** [+5.80, +12.39] |
| val | own-crop OKS | 0.8866 | 0.8095 | 0.8582 | +0.0487 [+0.032, +0.068] |
| **test (225)** | **AP** | 78.97 | 65.79 | **71.41** | **+5.62** [+3.31, +7.92] |
| test | own-crop OKS | 0.8810 | 0.8034 | 0.8423 | +0.0389 [+0.024, +0.055] |

- 개 val/test에는 NMS 삭제가 없으므로, 차이는 순수한 자세 품질의 차이입니다.
- A3에는 val로 조정한 하이퍼파라미터가 없습니다. "A3 > NuWa"를 실험 전에 가설로 세우고 test에서 한 번 확인했습니다. **주 추정치는 test 값**입니다.
- baseline 80.36과 NuWa 65.31은 백지승 님의 결과(80.36, 65.30)와 독립적으로 일치합니다.

### 4.2 말: 박재영 님 anchor (SKP 적용)

| 지표 | NuWa | A3 (obs) | A3 − NuWa (95% CI) |
|---|---:|---:|---|
| AP | 84.67 | 85.05 | +0.37 [−2.00, +3.49] |
| own-crop OKS | 0.9186 | 0.9132 | −0.0055 [−0.0158, +0.0055] |
| NMS 없는 AP | 86.94 | 86.59 | −0.35 |

공식 AP의 +0.37은 29917의 NMS 효과(7255가 살아남음)에서 왔습니다. 자세 품질로는 차이가 감지되지 않습니다.

### 4.3 해석

| 가설 | 판정 |
|---|---|
| 말이 둔감한 케이스 (SKP가 이미 12% 제거, val 30개) | 지지됨. OFP가 40%를 모두 감당하는 개에서는 ranking이 결정적입니다. |
| LS 목적함수가 과제와 어긋남 | 주된 원인으로는 기각. 목적함수상의 개선이 개에서 큰 AP 향상으로 이어졌습니다. |
| attention SVD 오차가 병목 | 기각(4.6절). 남은 손실의 약 31%만 attention에서 옵니다. |

참고로 백지승 님의 Taylor(val 75.15)와 A3(val 74.25)는 비슷한 수준입니다. 하지만 코드와 보정 데이터 처리가 다르므로 **직접 비교는 아직 불가**합니다. A3는 label과 역전파가 필요 없다는 비용상 이점이 있습니다.

### 4.4 보정 seed 강건성 (dog val)

seed는 LS 보정에 쓰는 crop 128개의 선택과, 활성값 수집 시 학습용 증강의 난수를 함께 바꿉니다.

| 보정 seed | NuWa AP | A3 AP | ΔAP (95% CI) | ΔOKS (95% CI) |
|---|---:|---:|---|---|
| 42 | 65.31 | 74.25 | +8.94 [+5.80, +12.39] | +0.0487 [+0.032, +0.068] |
| 1 | 65.71 | 74.23 | +8.52 [+5.07, +12.64] | +0.0492 [+0.032, +0.068] |
| 2 | 64.42 | 74.14 | +9.72 [+5.47, +14.19] | +0.0493 [+0.028, +0.073] |
| **평균 ± SD** | 65.15 ± 0.66 | 74.21 ± 0.06 | **+9.06 ± 0.61** | **+0.0491 ± 0.0003** |

- seed 간 ΔAP의 SD(0.61)는 평가 표본에서 오는 불확실성(bootstrap SD 약 1.7)보다 훨씬 작습니다. 정밀도를 높이려면 seed 반복보다 평가 표본 확대(test, 다른 종, split 2·3)가 효과적입니다.
- AP의 seed 간 SD는 NuWa 0.66, A3 0.06으로 달랐지만, OKS 기준으로는 두 방법 모두 SD 약 0.0005로 같습니다. AP의 차이는 신뢰도 순서와 임계값 경계 판정에서 온 것으로 보이므로, **"A3가 seed에 더 안정적"이라고 주장하지는 않습니다.**

### 4.5 A4 (greedy OBS) vs A3 (dog val, seed 42)

| 비교 | 관측값 | 95% CI |
|---|---:|---|
| A4 − A3, AP | +0.60 | [−1.39, +2.50] |
| A4 − A3, OKS | +0.0051 | [−0.0068, +0.0165] |

점추정은 양의 방향이지만 신뢰구간이 0을 포함합니다. 제거 뉴런 간 상호작용을 반영해도 감지할 만한 이득이 없으므로, 계산 비용이 훨씬 작은 **A3를 주 방법으로 채택**합니다. A4는 상한 확인용으로만 보고합니다.

**실제 보정 후 MSE (A3 → A4, block별 감소 배율):**

| block | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A3 MSE (×10⁻³) | 14.3 | 2.54 | 3.20 | 2.75 | 2.61 | 3.11 | 3.80 | 3.84 | 3.41 | 3.44 | 3.39 | 2.22 |
| A4 MSE (×10⁻³) | 3.55 | 2.19 | 2.75 | 2.64 | 2.51 | 2.98 | 3.62 | 3.72 | 3.25 | 3.36 | 3.23 | 2.11 |
| 감소 배율 | **4.02** | 1.16 | 1.16 | 1.04 | 1.04 | 1.04 | 1.05 | 1.03 | 1.05 | 1.03 | 1.05 | 1.05 |

- **block 3–11에서는 A3가 이미 greedy 해에 거의 도달해 있습니다**(A4의 추가 감소 3–5%). 한 번에 하나씩 제거한다는 근사의 오차가 작다는 뜻입니다.
- **차이가 큰 곳은 block 0뿐입니다(4.0배).** A3에서는 block 0의 오차가 다른 block보다 4–6배 컸고, A4가 이를 다른 block 수준으로 낮췄습니다. 첫 block의 특징은 서로 강하게 상관되어 있어서(말에서도 block 0의 Gram 행렬이 절단 아래 고유값 564개로 가장 특이했음), 비슷한 뉴런을 한꺼번에 제거하는 A3의 약점이 여기서 드러난 것으로 보입니다.
- 그런데도 AP와 OKS의 차이는 감지되지 않았습니다. block 0의 재구성 오차가 최종 정확도의 주된 병목은 아니었거나, 효과가 평가 표본의 해상도(ΔOKS 약 ±0.012) 아래에 있는 것으로 보입니다.
- 비용을 줄인 변형으로 **block 0에만 A4를 쓰고 나머지는 A3를 쓰는 혼합**도 가능합니다. 다만 위 결과상 기대 이득이 작아 우선순위는 낮습니다.

### 4.6 손실 분해와 예산 배분 (dog val, MAC −40%)

**MLP만으로 40% 제거 (`--skip-attention`):**

| 조건 | NuWa | A3 | A3 − NuWa (95% CI) |
|---|---:|---:|---|
| attention SVD + MLP (기본) | 65.31 | 74.25 | +8.94 [+5.80, +12.39] |
| MLP만 | 51.88 | 63.01 | +11.13 [+6.13, +16.61] (ΔOKS +0.0732) |

MLP가 감당하는 몫이 클수록 ranking의 효과가 커집니다(두 효과의 차이 자체를 검정한 것은 아님). 또 같은 예산에서 attention SVD를 함께 쓰는 기본 방식이 MLP만 쓰는 방식보다 NuWa 기준 +13.4pt, A3 기준 +11.2pt 높습니다.

**attention SVD만 적용 (`--skip-mlp`, 분석용으로 추가한 옵션):**

| 단계 | 누적 MAC 감소 | AP | 단계별 ΔAP | 단계별 ΔOKS |
|---|---:|---:|---:|---:|
| baseline | 0% | 80.36 | — | — |
| + attention SVD | 11.00% | 78.46 | −1.90 [−3.32, −0.35] | −0.0076 |
| + MLP 제거와 보정 (A3) | 40.05% | 74.25 | −4.21 | −0.0208 |

*MLP 단계의 값은 두 행의 차이입니다. 순서에 의존하는 근사 분해이며, 손실이 정확히 더해지는 관계는 아닙니다.*

| 단계 | AP 손실 / MAC 1%p | OKS 손실 / MAC 1%p |
|---|---:|---:|
| attention SVD | 0.17 | 0.00069 |
| MLP, A3 | 0.14 | 0.00072 |
| MLP, NuWa | 0.45 | 0.0027 |

해석은 세 가지입니다.

- A3 적용 후에도 남은 손실의 약 69%가 MLP 쪽에 있으므로, **추가 개선 여지는 MLP 쪽에 더 큽니다.**
- NuWa의 선택으로는 MLP가 MAC당 약 2.6배 비쌌지만, A3로 바꾸면 두 경로의 **평균** 비용이 비슷해집니다.
- 최적 배분은 평균이 아니라 **한계** 비용이 같아지는 지점에서 정해집니다. 따라서 현재 비율(`energy_ratio(rate)`, 이번 조건에서 약 40:60)이 최적인지는 총 MAC을 고정하고 비율을 바꾸는 실험으로만 판단할 수 있습니다. 위 표는 "A3 하에서는 배분 조정의 이득이 NuWa 때보다 작을 가능성"을 시사하는 정도입니다.

---

## 5. 한계

- 종 하나(개), split 하나(1)의 결과입니다. 보정 seed는 3개(42/1/2)로 확인했고, test는 seed 42만 평가했습니다.
- 개 실험은 **SKP 없는** 조건입니다. SKP를 포함한 전체 NuWa 조건(말)에서는 효과가 감지되지 않았습니다.
- A3는 뉴런을 한 번에 하나씩 제거하는 근사이고(제거 뉴런 간 상호작용은 무시), 목적함수는 보정 128 crop에 대한 표본 내 재구성 오차입니다.
- 지연시간은 노트북 GPU에서 1회 측정이라 보고하지 않았습니다. 기계 간 비교는 불가합니다.
- test split을 한 번 사용했습니다. 이후 변형 선택(A4, blend, damp 등)은 **val에서만** 하고, 최종 선택 하나만 마지막에 test로 평가합니다. A4와 손실 분해(4.5–4.6절)는 모두 val 결과입니다.
- 4.6절의 손실 분해는 단계 순서에 의존하는 근사입니다.

## 6. 다음 단계와 요청 사항

**다음 실험 (서준교):**

완료: 보정 seed 반복(4.4), A4 비교(4.5), 손실 분해(4.6).

1. **같은 파이프라인에서 Taylor 비교:** A3(label·역전파 없음)와 Taylor(label·역전파 필요)의 정확도와 비용을 같은 조건에서 비교합니다.
2. **A3 + 순차·teacher-target 보정:** 남은 손실의 대부분인 MLP 쪽을 직접 줄이는 방향입니다. 앞 block의 오차를 뒤 block의 보정이 보상하게 합니다. 백지승 님의 순차 보정을 확장하는 작업이라 역할 분담을 먼저 합의합니다.
3. **attention/MLP 예산 배분:** `--attention-energy` 옵션을 추가해, 총 MAC 40%를 고정한 채 비율을 바꿔 val에서 비교합니다. 4.6절 분석상 효과는 1, 2번보다 작을 것으로 예상합니다.

**팀에 요청:**

- **박재영 님:** `derive`의 `--checkpoint` 전달 버그를 main에 반영해 주세요.
- **백지승 님:** 코드와 저장한 보정 텐서, 그리고 crop 재현성 문제를 **어떻게** 고쳤는지 공유해 주세요(학습용 증강을 끈 건지, 샘플 순서나 seed를 고정한 건지). A3와 Taylor, 순차 보정을 같은 조건에서 결합할 계획입니다.
- **전원:** 평가 보고에 own-crop OKS와 bootstrap CI를 함께 넣는 것을 제안합니다(`analyze_eval.py`).

---

## 부록 A. 재현 방법

필요한 파일은 `nuwa/method/ranking.py`, `nuwa/tests/test_ranking.py`, `apply_ranking_edits.py`(기존 파일 3개에 최소 수정을 적용하며 CRLF를 보존하고 여러 번 실행해도 안전함), `analyze_eval.py`, `ap10k_eval.py`(NumPy만 사용)입니다.

```console
python apply_ranking_edits.py
python main.py self-test
python main.py prepare --species dog
set B=outputs\horse_base\comparison\models\baseline.pth
python main.py prune --base-checkpoint %B% --species dog --pruning-rate 0.4 --ranking nuwa --out-dir outputs\dog\ofp_nuwa
python main.py prune --base-checkpoint %B% --species dog --pruning-rate 0.4 --ranking obs  --out-dir outputs\dog\ofp_obs
python main.py evaluate --checkpoint outputs\dog\ofp_obs\edge.pth --split test --out-dir outputs\dog\test\obs
python analyze_eval.py --gt data\ap-10k\annotations\species\dog\ap10k-test-split1.json --models baseline=outputs\dog\test\baseline nuwa=outputs\dog\test\nuwa obs=outputs\dog\test\obs --reference nuwa
```

4.4–4.6절의 추가 실험은 다음과 같습니다(평가와 분석 명령은 4.1절과 같은 형식).

```console
python main.py prune --base-checkpoint %B% --species dog --pruning-rate 0.4 --ranking obs --seed 1 --out-dir outputs\dog\ofp_obs_s1
python main.py prune --base-checkpoint %B% --species dog --pruning-rate 0.4 --ranking obs_iter --out-dir outputs\dog\ofp_obsiter
python main.py prune --base-checkpoint %B% --species dog --pruning-rate 0.4 --skip-attention --ranking obs --out-dir outputs\dog\ofp_mlp_obs
python main.py prune --base-checkpoint %B% --species dog --pruning-rate 0.4 --skip-mlp --out-dir outputs\dog\ofp_attn_only
```

`--skip-mlp`은 `pruning.py`에 두 군데를 추가한 분석용 옵션입니다. `--skip-attention` 인자 아래에 `parser.add_argument("--skip-mlp", action="store_true", ...)`를, `prune_count = max(0, ...)` 줄 아래에 `if args.skip_mlp: prune_count = 0`을 넣었습니다.

개 test 부분집합은 `prepare`가 만들지 않으므로, 공식 `ap10k-test-split1.json`에서 `category_id == 8`(dog)만 걸러 `data/ap-10k/annotations/species/dog/`에 생성했습니다(225개체, 200장).

## 부록 B. 말 block별 실제 보정 후 MSE (NuWa → A3)

| block | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 감소 배율 | 2.75 | 5.49 | 3.07 | 3.94 | 3.96 | 3.06 | 3.06 | 2.66 | 3.05 | 3.36 | 2.93 | 3.95 |
| 절단 아래 고유값 수 | 564 | 159 | 55 | 32 | 22 | 30 | 36 | 61 | 193 | 125 | 143 | 197 |

block 8–11은 보정 Gram 행렬이 수치적으로 특이합니다(조건수 10¹⁶ 이상). A3는 감쇠된 역행렬을 쓰므로 영향을 받지 않습니다.
