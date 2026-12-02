# Taylor와 A3의 결합: 뉴런 선택 기준 비교

> 서준교 · 2026-12-01 (최종본: 잔차 기반 Taylor와 test 확인 반영) · 전체 맥락은 `NuWa_OFP_RankingA_Summary.md` 참고

## 요약

1. **세 가지 결합 방법 모두 확인 평가(개 test)에서 Taylor를 넘지 못했습니다.** 휴리스틱 두 가지(rank blend, 곱셈)와 원리적 결합 한 가지(잔차 기반 Taylor)를 시험했습니다.
2. **잔차 기반 Taylor는 val에서 Taylor를 유의하게 앞섰지만 test에서 재현되지 않았습니다.** val ΔOKS +0.0077 [+0.0025, +0.0141]이었으나 test에서는 −0.0026 [−0.0080, +0.0029]입니다. 수치 미분 테스트와 실제 모델 대조(오차 8.5×10⁻⁸)로 구현이 정확함을 확인했으므로, **올바르게 구현했는데도 이득이 없었다**는 음성 결과입니다.
3. **개 test에서 Taylor, 블렌드, 잔차 Taylor는 서로 구분되지 않습니다**(차이 ±0.005 OKS 이내). A3는 Taylor보다 OKS 0.013 낮습니다.
4. **원인은 "좋은 선택의 영역이 넓다"는 데 있습니다.** Taylor와 A3는 block마다 250–440개의 다른 뉴런을 남기지만 결과가 비슷하고, NuWa의 선택은 두 방법과 무작위 수준으로만 겹칩니다. Taylor는 이미 그 넓은 영역 안에 있습니다.
5. **결론: 뉴런 순위를 더 다듬는 작업은 여기서 멈춥니다.** label을 쓸 수 있으면 Taylor, 없으면 A3를 권합니다. 남은 개선 여지는 보정 방식, 층별 예산 배분, attention 압축에 있습니다.

---

## 1. 배경: 두 점수가 보는 것

| | Taylor (백지승 님) | A3 (서준교) |
|---|---|---|
| 점수 | $\dfrac{1}{N}\sum_i \Bigl\lvert \sum_t h^{(i)}_{tj}\, d^{(i)}_{tj} \Bigr\rvert$ | $\dfrac{\lVert w_j\rVert^2}{[S^{-1}]_{jj}} = \lVert h_j\rVert^2\lVert w_j\rVert^2(1-R_j^2)$ |
| 보는 손실 | 최종 자세 손실 (네트워크 끝까지) | 해당 block의 출력 재구성 오차 (국소) |
| FC2 보정 | 보정 **없이** 뺄 때 (1차 근사) | 최적 보정 **후** (정확한 값) |
| 중복 뉴런 | 반영 못 함 | 반영함 ($R_j^2 = 1$이면 점수 0) |
| 필요한 것 | 정답 label, 역전파 | forward 특징만 |

- $h_{tj}$: crop $i$, token $t$에서 뉴런 $j$의 GELU 출력, $d_{tj} = \partial\mathcal{L}_i/\partial h_{tj}$ (Taylor의 게이트 기울기는 $\sum_t h_{tj} d_{tj}$와 같음)
- $w_j$: FC2의 $j$번째 열, $S = H^\top H$ (보정 특징의 Gram 행렬), $R_j^2$: 다른 뉴런으로 $h_j$를 설명하는 비율

Taylor는 "과제에 중요한가"를, A3는 "보정으로 복구할 수 없는가"를 봅니다. 서로의 약점을 보완하므로 결합하면 더 나을 것이라는 가설을 세웠습니다.

## 2. 결합 방법

**(1) Rank blend (`taylor_obs`, 휴리스틱)**

$$
s_j = (1-\lambda)\,\mathrm{rank}\bigl(s_j^{\text{Taylor}}\bigr) + \lambda\,\mathrm{rank}\bigl(s_j^{\text{A3}}\bigr), \qquad \lambda = 0.5
$$

block 안에서 두 점수를 각각 순위로 바꾸고 0~1로 정규화한 뒤 더합니다. 두 점수는 단위와 크기 범위가 달라서 원래 값을 그대로 더할 수 없습니다. λ는 실험 전에 0.5로 고정했습니다.

**(2) 곱셈 결합 (`taylor_unique`, 휴리스틱)**

$$
s_j = s_j^{\text{Taylor}} \cdot (1 - R_j^2)
$$

"과제에 중요한 정도를, FC2 보정으로 복구 가능한 만큼 깎는다"는 의도입니다.

**(3) 잔차 기반 Taylor (`taylor_resid`, 원리적 결합)**

뉴런 $j$ 하나를 빼고 FC2를 보정 데이터로 다시 맞추면, MLP 출력의 변화는 **어떤 입력에서든** $-r_j w_j^\top$입니다. 여기서 $r_j$는 $h_j$ 중 다른 뉴런이 대신할 수 없는 잔차입니다.

$$
r_j = h_j - H_{-j}\beta_j, \qquad R = H\,S^{-1}\,\mathrm{diag}\bigl(1/[S^{-1}]_{jj}\bigr)
$$

($\beta_j$는 보정 데이터에서 $h_j$를 다른 뉴런으로 회귀한 계수이고, 모든 뉴런의 잔차는 행렬곱 한 번으로 구해집니다.) 따라서 "뉴런 $j$를 빼고 보정"할 때의 자세 손실 변화(1차)는 $-\sum_t r_{tj}\,d_{tj}$이고, 점수는

$$
s_j^{\text{res}} = \frac{1}{N}\sum_i \Bigl|\sum_t r^{(i)}_{tj}\, d^{(i)}_{tj}\Bigr|
$$

입니다. Taylor의 $h_j$를 잔차 $r_j$로 **바꿔 넣은** 형태로, Taylor의 과제 관련성과 A3의 보정 모델을 근사 없이 하나의 식으로 합칩니다. 잔차 계산에는 A3와 같은 감쇠 역행렬을 씁니다. (2)의 곱셈은 이 식을 단순히 크기만 $(1-R_j^2)$배로 줄인 휴리스틱이며, 잔차의 방향이 손실 기울기와 이루는 관계를 반영하지 못합니다.

**잔차 Taylor 구현의 검증**

| 확인 항목 | 결과 |
|---|---|
| 잔차 공식 = 실제 회귀 잔차 (NumPy) | 일치 |
| 보정 데이터로 FC2를 다시 맞추면, 보정에 쓰지 않은 새 입력에서도 출력 변화가 정확히 $-r_j w_j^\top$ (NumPy) | 일치 |
| $\lVert r_j\rVert^2\lVert w_j\rVert^2$ = A3 (NumPy) | 일치 |
| 작은 모델에서 점수 = "뉴런 제거 + 보정"을 실제 적용한 손실의 수치 미분 (PyTorch, float64) | 일치 |
| 실제 ViTPose-B에서, 같은 역전파로 얻은 일반 Taylor vs 백지승 님 Taylor | 상대 오차 **8.5×10⁻⁸** |

## 3. 실험 설정

| 항목 | 값 |
|---|---|
| 모델 / 압축 | ViTPose-B, MAC −40.05%, 52.51M params (모든 변형 동일) |
| 출발점 | 원본 checkpoint (SKP 없음). OFP가 실제로 손실을 만드는 조건 |
| 공통 조건 | 같은 고정 train crop(백지승 님 방식, 두 실행의 crop 해시 일치 확인), 같은 보정 특징, 같은 attention SVD, 같은 FC2 최소제곱 |
| 바뀐 것 | 뉴런 선택 기준만 |
| 실행 도구 | `run_ranking_matrix.py --base-checkpoint` |
| 평가 | 주 지표 own-crop OKS, 보조 지표 AP. 이미지 단위 paired bootstrap (B=20,000) |
| 종 / 평가 세트 | 말 val (30개체), 개 val (110개체), 개 **test** (225개체, 확인 평가) |

**사전에 정한 판정 기준:** 결합 방법이 Taylor와 A3 중 나은 쪽보다 val에서 ΔOKS 신뢰구간이 0을 넘으면, test에서 **한 번만** 확인합니다. test에서도 넘어야 채택합니다.

## 4. 결과

### 4.1 말 (val, 30개체)

| 변형 | AP | own-crop OKS | Taylor 대비 ΔOKS (95% CI) | A3 대비 ΔOKS (95% CI) |
|---|---:|---:|---|---|
| baseline | 85.06 | 0.9098 | | |
| NuWa | 79.18 | 0.8853 | −0.0147 [−0.040, +0.005] | |
| Taylor | 83.18 | 0.9001 | — | |
| A3 | 83.57 | 0.9126 | +0.0125 [+0.001, +0.023] | — |
| 블렌드 | 84.48 | 0.9121 | +0.0120 [+0.004, +0.020] | −0.0005 [−0.012, +0.013] |
| 곱셈 결합 | 80.10 | 0.8956 | −0.0045 [−0.016, +0.006] | −0.0170 [−0.035, −0.001] |

잔차 Taylor는 개 test에서 채택되지 않아 말에서는 실행하지 않았습니다.

### 4.2 개 (val, 110개체)

| 변형 | AP | own-crop OKS | Taylor 대비 ΔAP (95% CI) | Taylor 대비 ΔOKS (95% CI) |
|---|---:|---:|---|---|
| baseline | 80.36 | 0.8866 | | |
| NuWa | 65.31 | 0.8095 | | −0.0563 [−0.073, −0.042] |
| Taylor | 74.74 | 0.8658 | — | — |
| A3 | 74.25 | 0.8582 | −0.50 [−2.74, +1.60] | −0.0076 [−0.019, +0.004] |
| 블렌드 | 76.03 | 0.8719 | +1.29 [−0.10, +2.61] | +0.0061 [+0.0001, +0.0131] |
| 곱셈 결합 | 70.99 | 0.8419 | −3.75 [−6.24, −1.59] | −0.0239 [−0.035, −0.013] |
| 잔차 Taylor | 76.53 | 0.8735 | +1.78 [+0.41, +3.07] | +0.0077 [+0.0025, +0.0141] |

val에서는 블렌드(경계선)와 잔차 Taylor(두 지표 모두 유의)가 사전 기준을 넘어 test 확인 대상이 되었습니다.

### 4.3 개 (test, 225개체): 확인 평가

| 변형 | AP | own-crop OKS | Taylor 대비 ΔAP (95% CI) | Taylor 대비 ΔOKS (95% CI) | 판정 |
|---|---:|---:|---|---|---|
| baseline | 78.97 | 0.8810 | | | |
| Taylor | 74.60 | 0.8554 | — | — | |
| A3 | 71.41 | 0.8423 | −3.19 [−4.90, −1.39] | −0.0131 [−0.021, −0.005] | Taylor가 나음 |
| 블렌드 | 74.04 | 0.8575 | −0.56 [−1.99, +1.11] | +0.0021 [−0.004, +0.009] | **재현 안 됨** |
| 잔차 Taylor | 73.75 | 0.8529 | −0.85 [−2.03, +0.39] | −0.0026 [−0.008, +0.003] | **재현 안 됨** |

블렌드는 A3보다는 test에서도 유의하게 낫습니다(ΔAP +2.63 [+1.34, +4.08], ΔOKS +0.0152 [+0.009, +0.022]). NuWa의 test OKS(0.8034, 같은 모델의 앞선 평가) 기준으로 OFP 손실 회복률은 Taylor 67%, 블렌드 70%, 잔차 Taylor 64%, A3 50%입니다.

### 4.4 val과 test가 다른 이유 (탐색적 분석)

아래는 결과를 본 뒤에 한 분석이라 판정에는 쓰지 않습니다. 신뢰구간에서 표준오차를 역산해 val과 test의 효과 차이를 검정했습니다.

| | val과 test 효과의 차이 | 차이의 z 값 | 두 세트를 합친 추정 (95% CI) |
|---|---:|---:|---|
| 블렌드 | +0.0040 | 0.84 | +0.0042 [−0.0005, +0.0089] |
| 잔차 Taylor | +0.0103 | 약 2.5 | +0.0022 [−0.0017, +0.0062] |

- **블렌드:** val과 test가 서로 모순되지 않습니다. 작은 양의 효과가 있을 수 있지만, 지금 표본으로는 0과 구분되지 않습니다.
- **잔차 Taylor:** 차이가 우연으로 보기에는 큽니다. val에서 여러 변형을 차례로 비교한 다중 비교의 영향이거나, bootstrap 신뢰구간이 실제 불확실성을 과소평가했을 가능성이 있습니다.
- **교훈:** val 110개체 하나에서 나온 유의한 결과는 test 확인 전까지 믿을 수 없습니다. test를 따로 남겨 둔 절차 덕분에 두 번의 잘못된 채택을 막았습니다.

### 4.5 종합

| 종 (평가) | Taylor vs A3 | 블렌드 | 곱셈 결합 | 잔차 Taylor |
|---|---|---|---|---|
| 말 (val) | A3가 나음 (경계선) | A3와 같음 | 유의하게 나쁨 | (실행 안 함) |
| 개 (val) | 차이 없음 | Taylor보다 나음 (경계선) | 유의하게 나쁨 | Taylor보다 나음 |
| **개 (test)** | **Taylor가 나음** | **Taylor와 같음** | (평가 안 함) | **Taylor와 같음** |

## 5. 선택된 뉴런의 겹침 (개, Jaccard 지수)

block마다 3,072개 중 1,552개를 남깁니다. 두 방법이 **무작위로** 고를 때의 기대 Jaccard는 약 **0.34**입니다.

| 비교 | Jaccard (block별 범위) | block당 서로 다르게 고른 뉴런 |
|---|---:|---:|
| Taylor – A3 | 0.56 – 0.72 | 약 250–440 |
| 블렌드 – Taylor | 0.76 – 0.86 | 약 110–210 |
| 블렌드 – A3 | 0.75 – 0.84 | 약 130–220 |
| **NuWa – Taylor** | **0.30 – 0.42** | 무작위 수준 |
| **NuWa – A3** | **0.21 – 0.46** | 무작위 수준 또는 그 아래 |

**해석.**

- **Taylor와 A3는 하나의 무리를 이룹니다.** 원리가 다른데도 서로 꽤 일치하고, NuWa와는 무작위 수준으로만 겹칩니다.
- **좋은 선택은 하나가 아니라 넓은 영역입니다.** Taylor와 A3는 block마다 수백 개의 다른 뉴런을 남기지만 정확도 차이는 작습니다. 은닉 뉴런 사이의 중복성이 커서 FC2 보정이 선택의 차이를 흡수하기 때문으로 보입니다.
- **핵심은 NuWa가 저지르는 큰 실수를 피하는 것입니다.** NuWa와 두 방법의 차이(AP 9pt 이상)는 크고, 그 영역 안에서의 차이는 작습니다.
- 4.3절의 결과(Taylor, 블렌드, 잔차 Taylor가 test에서 ±0.005 OKS 이내)는 이 해석과 정확히 맞습니다. 결합 방법들은 넓은 영역 **안에서** 위치를 조금 바꿀 뿐입니다.

**A3는 일부 block에서 NuWa와 반대로 고릅니다.** block 3–6에서 NuWa–A3 Jaccard는 0.21–0.26으로 무작위보다 낮습니다. 하나의 설명은 다음과 같습니다. NuWa는 평균 활성값이 큰 뉴런을 남기는데, 이런 뉴런들은 공통의 평균 방향 성분을 크게 공유합니다. A3의 Gram 행렬은 평균을 빼지 않으므로 이들이 서로를 잘 설명하게 되어($R_j^2$가 큼) 먼저 제거됩니다. 즉 **NuWa가 가장 중요하다고 보는 뉴런이 A3 관점에서는 가장 중복된 뉴런**입니다. 이는 아직 가설이고, 뉴런의 평균 활성값과 $1 - R_j^2$의 상관으로 확인할 수 있습니다.

## 6. 계산 비용 (개, 노트북 RTX 4050)

| 변형 | 실행 시간 (초) | 포함된 작업 |
|---|---:|---|
| NuWa | 184 | 특징 수집(이후 변형이 공유) + LS |
| Taylor | 175 | Taylor 역전파(GPU) + LS |
| A3 | 289 | A3 계산(CPU) + LS |
| 블렌드 | 291 | A3 계산 + LS (Taylor 재사용) |
| 곱셈 결합 | 287 | $1-R^2$ 계산 + LS (Taylor 재사용) |

잔차 Taylor는 별도 실행이라 같은 표에 넣지 않았습니다. Taylor 역전파 한 번에 잔차 투영(CPU에서 역행렬, GPU에서 float64 행렬곱)이 더해지는 비용입니다.

캐시 때문에 단계별 비용을 정확히 나눌 수는 없지만, **A3가 Taylor보다 빠르지 않았다**는 점은 분명합니다. A3는 CPU 단일 스레드로 block마다 3072×3072 행렬의 고유값과 역행렬을 계산하고, Taylor 역전파는 GPU에서 돌기 때문입니다. 따라서 **A3의 이점은 속도가 아니라 정답 label이 필요 없다는 점**입니다.

## 7. 결론과 권고

| 용도 | 권장 방법 | 근거 (개 test) |
|---|---|---|
| label 사용 가능 | **Taylor** | 가장 단순하고, 세 결합 방법과 구분되지 않음 |
| label 사용 가능, 종에 따른 안전성 중시 | 블렌드 (선택) | 말 val에서 Taylor보다 나았고, 개 test에서는 Taylor와 같음 |
| label 없이 | **A3** | NuWa 대비 큰 개선(test AP +5.6). Taylor보다 OKS 0.013 낮음 |

**최준혁 님의 개과·소과 테스트에는** Taylor(주 후보)와 A3(label 없는 대안)를 넘기고, 여유가 있으면 블렌드를 함께 넘겨 종에 따른 안전성을 더 확인할 것을 권합니다.

## 8. 한계

- 말은 val 30개체, 개는 val 110개체와 test 225개체입니다. 말의 결론은 근거가 약합니다.
- 보정 seed 하나(42)의 결과입니다.
- 두 종 모두 SKP 없는 조건입니다. SKP anchor에서 시작하면 OFP 손실이 작아 차이가 드러나지 않을 수 있습니다(말에서 관찰됨).
- 이미지 수가 적을 때 percentile bootstrap은 불확실성을 과소평가하는 경향이 있습니다. 4.4절의 잔차 Taylor 사례가 그 가능성을 시사합니다.
- 5절의 반대 방향 해석은 아직 가설입니다.
- 지연시간은 측정하지 않았습니다. 모든 변형의 구조가 같으므로 추론 속도도 같습니다.

## 9. 다음 단계

1. **순위 개선은 종료합니다.** 휴리스틱 결합 두 가지와 원리적 결합 한 가지가 모두 test에서 Taylor를 넘지 못했습니다.
2. **순위 이외의 개선:** teacher-target 보정(앞 block의 오차까지 보상), 비균일 층별 예산, attention 압축.
3. **평가 표본 확대:** val 110개체로는 OKS 약 0.005 수준의 차이를 안정적으로 판별하기 어렵습니다. 박재영 님의 교차검증, 여러 종을 합친 평가와 연계합니다.
4. **(선택) 무작위 선택 대조군:** NuWa의 활성값 점수가 무작위보다 나은지, 같은지, 오히려 해로운지 정량화합니다.

## 재현 명령

```console
set B=outputs\horse_base\comparison\models\baseline.pth
python -m nuwa.experiments.run_ranking_matrix --base-checkpoint %B% --species dog --variants activation taylor obs taylor_obs taylor_unique --out-dir outputs\matrix\dog_noskp --evaluate
python -m nuwa.experiments.run_ranking_matrix --base-checkpoint %B% --species dog --variants taylor taylor_resid --out-dir outputs\matrix\dog_resid --evaluate

set G=data\ap-10k\annotations\species\dog\ap10k-val-split1.json
set M1=outputs\matrix\dog_noskp\evaluation
set M2=outputs\matrix\dog_resid\evaluation
python analyze_eval.py --gt %G% --models baseline=%M1%\baseline activation=%M1%\activation taylor=%M1%\taylor obs=%M1%\obs taylor_obs=%M1%\taylor_obs taylor_unique=%M1%\taylor_unique --reference taylor
python analyze_eval.py --gt %G% --models taylor=%M2%\taylor taylor_resid=%M2%\taylor_resid obs=%M1%\obs taylor_obs=%M1%\taylor_obs --reference taylor

set T=data\ap-10k\annotations\species\dog\ap10k-test-split1.json
python main.py evaluate --checkpoint outputs\matrix\dog_resid\taylor_resid\edge.pth --split test --out-dir outputs\matrix\dog_resid\test\taylor_resid
python analyze_eval.py --gt %T% --models taylor=outputs\matrix\dog_resid\test\taylor taylor_resid=outputs\matrix\dog_resid\test\taylor_resid taylor_obs=outputs\matrix\dog_noskp\test\taylor_obs obs=outputs\matrix\dog_noskp\test\obs --reference taylor
```

두 실행은 같은 고정 crop을 쓰므로(`fixed_crops_metadata.json`의 해시 일치) 결과를 그대로 짝지어 비교할 수 있습니다. 말은 `--species horse`, 출력 폴더 `outputs\matrix\horse_noskp`로 실행합니다. test 평가는 다른 변형에도 같은 형식으로 실행합니다. 잔차 Taylor 구현은 `nuwa/experiments/taylor_residual.py`, 검증은 `nuwa/experiments/tests/test_taylor_residual.py`에 있습니다.

## 부록: block별 Jaccard 지수 (개)

| block | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Taylor – A3 | 0.56 | 0.72 | 0.62 | 0.61 | 0.58 | 0.59 | 0.61 | 0.64 | 0.65 | 0.64 | 0.65 | 0.65 |
| 블렌드 – Taylor | 0.76 | 0.86 | 0.79 | 0.78 | 0.77 | 0.77 | 0.78 | 0.79 | 0.80 | 0.79 | 0.80 | 0.81 |
| 블렌드 – A3 | 0.75 | 0.84 | 0.79 | 0.79 | 0.76 | 0.78 | 0.79 | 0.81 | 0.82 | 0.82 | 0.82 | 0.81 |
| NuWa – Taylor | 0.40 | 0.34 | 0.41 | 0.31 | 0.36 | 0.35 | 0.33 | 0.38 | 0.42 | 0.42 | 0.36 | 0.30 |
| NuWa – A3 | 0.42 | 0.37 | 0.29 | 0.21 | 0.25 | 0.26 | 0.29 | 0.34 | 0.45 | 0.46 | 0.41 | 0.29 |
