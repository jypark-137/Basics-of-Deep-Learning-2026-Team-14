# 말: SKP 없이 원본에서 바로 OFP를 적용한 실험

> 서준교 · 2026-11-30 · 전체 맥락은 `NuWa_OFP_RankingA_Summary.md` 4.7절 참고

## 요약

1. **SKP가 없으면 말에서도 NuWa OFP가 손실을 만들고, A3가 이를 회복합니다.** NuWa는 baseline보다 AP 5.9pt가 떨어지고, A3는 OKS 기준으로 그 손실을 사실상 전부 되찾습니다(ΔOKS +0.027, 95% CI [+0.005, +0.051]).
2. **따라서 SKP anchor에서 A3의 효과가 보이지 않았던 이유는 SKP 때문입니다.** SKP가 먼저 MLP 뉴런의 21%를 걷어내, OFP가 만들 손실 자체를 없앴습니다.
3. **SKP 없는 A3는 SKP를 포함한 원래 NuWa 전체와 통계적으로 구분되지 않습니다.** 다만 평가 개체가 30개라 동등성을 증명한 것은 아닙니다.

---

## 1. 실험 목적

SKP anchor에서 시작한 말 실험에서는 A3와 NuWa의 차이가 감지되지 않았습니다(ΔOKS −0.0055 [−0.016, +0.006]). 이 결과에 대해 두 가지 설명이 가능했습니다.

- **SKP 가설:** SKP가 먼저 잘라 OFP의 부담이 줄었고, 그래서 OFP가 만든 손실 자체가 작아 회복할 여지가 없었다.
- **종 가설:** 말이라는 종의 특성이나 작은 평가 세트(30개체) 때문이다.

종과 평가 세트를 고정한 채 **SKP 유무만 바꾸면** 두 가설을 구분할 수 있습니다. 이 실험은 두 가지 질문에 답합니다.

- **질문 1.** 말에서 효과가 없던 원인이 SKP인가?
- **질문 2.** A3를 쓰면 SKP가 여전히 필요한가?

## 2. 설정

| 항목 | 값 |
|---|---|
| 모델 | ViTPose-B, AP-10K split 1 |
| 종 / 평가 | 말 / val 30개체 (20장) |
| 압축 | MAC −40.05%, 52.51M params (모든 조건 동일) |
| 보정 | train 187개, 보정 crop 128개, seed 42 |
| SKP 없는 조건 | `prune --base-checkpoint` (원본 checkpoint에서 바로 OFP) |
| SKP 있는 조건 | 박재영 님 anchor (SKP 10,000 step, MLP 뉴런 21% 제거) |

두 조건 모두 최종 폭은 block당 1,552개로 같습니다. 출발점에 따라 OFP가 제거하는 뉴런의 비율이 다릅니다.

| | SKP anchor에서 시작 | 원본에서 시작 |
|---|---:|---:|
| OFP 시작 시 MLP 뉴런 | 29,119 | 36,864 |
| OFP가 제거하는 비율 | 36% | 49.5% |

## 3. 결과

| 모델 | 시작점 | AP | 평균 own-crop OKS |
|---|---|---:|---:|
| baseline | — | 85.06 | 0.9098 |
| NuWa | SKP anchor | 84.67 | 0.9186 |
| A3 | SKP anchor | 85.05 | 0.9132 |
| **NuWa** | **원본** | **79.18** | **0.8853** |
| **A3** | **원본** | **83.57** | **0.9126** |

*own-crop OKS: 각 GT의 crop에서 나온 예측과 그 GT 사이의 OKS. NMS와 매칭 순서에 영향받지 않는 자세 품질 지표로, 이 실험의 주 지표입니다.*

## 4. 질문 1: 원인이 SKP인가? → 지지됨

| 비교 (이미지 단위 paired bootstrap, B=20,000) | ΔAP (95% CI) | ΔOKS (95% CI) |
|---|---|---|
| OFP 손실: baseline − NuWa(원본) | +5.88 [+0.32, +13.04] | +0.0245 [−0.0005, +0.0526] |
| A3의 회복: A3(원본) − NuWa(원본) | +4.39 [−0.55, +10.62] | **+0.0272 [+0.0046, +0.0507]** |

- **SKP가 없으면 말에서도 OFP가 손실을 만듭니다.** SKP가 있을 때는 OFP 전후의 OKS 손실이 사실상 0이었습니다(anchor 0.9169 → NuWa 0.9186).
- **A3가 그 손실을 회복합니다.** 주 지표인 OKS에서 신뢰구간이 0을 포함하지 않고, A3(원본)의 OKS 0.9126은 baseline 0.9098과 같은 수준입니다. AP의 신뢰구간은 0을 약간 포함하는데, 평가 개체가 30개인 데서 오는 한계입니다.

**해석.** 인과 관계는 다음과 같습니다.

> SKP가 먼저 21% 제거 → OFP가 잘라야 할 양 감소(49.5% → 36%) → OFP 손실 자체가 작음 → 선택 기준을 바꿔도 회복할 여지가 없음

같은 종과 같은 평가 세트에서 SKP 유무만 바꾼 비교이므로, 앞서 개와 말을 비교한 것보다 인과적 근거가 강합니다.

참고로 같은 49.5%를 제거해도 NuWa의 OKS 손실은 말(−0.025)이 개(−0.077)보다 작습니다. 종 자체의 압축 민감도 차이도 있다는 뜻입니다.

## 5. 질문 2: A3를 쓰면 SKP가 필요한가? → 차이가 감지되지 않음

| 비교 (기준: A3, 원본에서 시작) | ΔAP (95% CI) | ΔOKS (95% CI) |
|---|---|---|
| A3(SKP) − A3(원본) | +1.48 [−2.01, +5.54] | +0.0006 [−0.0104, +0.0118] |
| NuWa 전체(SKP) − A3(원본) | +1.10 [−2.39, +4.57] | +0.0061 [−0.0057, +0.0196] |

- **모든 신뢰구간이 0을 포함합니다.** OKS 차이는 사실상 0입니다.
- **AP 차이도 image 29917 한 장에서 나옵니다.** 이 이미지는 말들이 겹쳐 OKS-NMS가 예측을 삭제하는 장면입니다. 이 이미지를 빼면 A3(원본) 89.96, A3(SKP) 90.00, NuWa(SKP) 90.53으로 차이가 거의 사라집니다.

**해석.** 말 val에서는 SKP 학습(10,000 step, 노트북 약 1.5시간) 없이 A3만으로 원래 NuWa 전체와 구분되지 않는 결과를 얻습니다. A3는 OFP 안에서 수 분이면 계산되므로, 사실이라면 파이프라인 비용을 크게 줄일 수 있습니다.

**단, 동등성을 증명한 것은 아닙니다.** 이 실험이 95%로 배제하는 범위는 원래 NuWa가 A3(원본)보다 **AP 4.6pt 또는 OKS 0.020 넘게 나은 경우**까지입니다. 그보다 작은 차이는 30개체로 구분할 수 없습니다.

## 6. 한계

- 평가 개체가 30개(20장)라 신뢰구간이 넓습니다. percentile bootstrap은 이미지 수가 적을 때 불확실성을 과소평가하는 경향이 있으므로, 실제 불확실성은 표의 구간보다 클 수 있습니다.
- 보정 seed 하나(42)의 결과입니다. 개에서는 seed 간 변동이 평가 표본 변동보다 훨씬 작았습니다(ΔAP SD 0.61).
- val만 평가했고, test는 쓰지 않았습니다.
- 한 종의 결과입니다. 개는 SKP 학습이 실패해(step 0 선택) 같은 비교를 할 수 없었습니다.

## 7. 다음 단계

1. **(선택) 말 test로 확인:** "SKP 없는 말에서 A3 > NuWa"를 미리 가설로 적어 두고, test에서 한 번만 평가합니다.
2. **다른 종에서 SKP 대체 가능성 확인:** SKP 학습이 정상적으로 되고 평가 개체가 많은 종에서, "A3(원본) 대 NuWa 전체(SKP)"를 비교합니다.
3. **팀 논의:** SKP를 생략해도 되는지는 팀 파이프라인 설계에 영향을 주므로, 2번 결과를 보고 결정합니다.

## 재현 명령

```console
set B=outputs\horse_base\comparison\models\baseline.pth
set G=data\ap-10k\annotations\species\horse\ap10k-val-split1.json
set E=outputs\repro\compare_obs\evaluation
python main.py prune --base-checkpoint %B% --species horse --pruning-rate 0.4 --ranking nuwa --out-dir outputs\horse_noskp\ofp_nuwa
python main.py prune --base-checkpoint %B% --species horse --pruning-rate 0.4 --ranking obs --out-dir outputs\horse_noskp\ofp_obs
python main.py evaluate --checkpoint outputs\horse_noskp\ofp_nuwa\edge.pth --out-dir outputs\horse_noskp\eval\nuwa
python main.py evaluate --checkpoint outputs\horse_noskp\ofp_obs\edge.pth --out-dir outputs\horse_noskp\eval\obs
python analyze_eval.py --gt %G% --models baseline=%E%\baseline nuwa_skp=%E%\nuwa obs_skp=%E%\obs nuwa_noskp=outputs\horse_noskp\eval\nuwa obs_noskp=outputs\horse_noskp\eval\obs --reference nuwa_noskp
python analyze_eval.py --gt %G% --models obs_noskp=outputs\horse_noskp\eval\obs obs_skp=%E%\obs nuwa_skp=%E%\nuwa --reference obs_noskp
```

`baseline.pth`는 `ap10k.pth`와 가중치가 같은 export 사본입니다(헤더의 원본 해시와 baseline AP 재현으로 확인). `--ranking`은 `apply_ranking_edits.py`로 추가한 옵션입니다.
