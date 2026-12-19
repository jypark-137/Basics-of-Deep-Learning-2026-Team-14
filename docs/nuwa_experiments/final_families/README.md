# 최종 실험: 과(family) 단위 MLP 뉴런 선택 비교

보고서 Results 절의 모든 수치를 만든 실험입니다. 같은 OFP 위에서 MLP 뉴런 선택 기준만 바꿔 Canidae와 Bovidae test split에서 비교합니다.

## 조건

| 항목 | 값 |
|---|---|
| 데이터 | AP-10K split 1 |
| Canidae | dog, fox, wolf (arctic fox는 이 split에 annotation 없음) |
| Bovidae | antelope, argali sheep, bison, buffalo, cow, sheep |
| 기본 모델 | 54종 전체로 학습한 ViTPose-B (`baseline.pth`, 입력 256×192, GT box) |
| 압축률 | pose 모델 행렬 MAC 40% 감소 (18.52 → 11.11 GMACs, 90.0M → 52.5M 파라미터) |
| SKP | 적용하지 않음 (뉴런 선택의 효과만 분리) |
| 비교 기준 | NuWa-OFP(activation), Taylor, A3(obs), Taylor+A3(rank 평균, λ=0.5) |
| 공통 | attention SVD, 블록별 MLP 폭, 보정 데이터, FC2 최소제곱 refit |
| 점수 데이터 | activation/Taylor: 과의 train crop 전체 (1,130 / 1,467) |
| 보정 데이터 | FC2 refit과 A3: train crop 128개 (블록당 24,576 token 특징) |
| 평가 | 공식 AP-10K AP(종별 AP의 동일 가중 평균), own-crop OKS, image-clustered paired bootstrap B=20,000 |
| test 사용 | 모든 기준과 λ를 정한 뒤 한 번만 평가 |
| 하드웨어 | RTX 4050 Laptop GPU, Windows, conda `nuwa_gpu` |

## 이번에 추가하거나 바꾼 코드

| 파일 | 종류 | 내용 |
|---|---|---|
| `tools/make_species_test_split.py` | 추가 | prepare가 만든 val subset과 같은 규칙으로 종별 test annotation(`ap10k-test-split<N>.json`) 생성 |
| `tools/ap10k_eval.py` | 수정 | **종별 AP를 계산해 평균**하도록 변경(xtcocotools COCOeval `useCats=1`과 동일). 이전에는 모든 종을 합쳐 계산해서 여러 종을 묶은 평가에서 공식 AP와 달랐음. 종이 하나면 결과가 이전과 같음 |
| `tools/analyze_eval.py` | 수정 | 종별 AP, 종별 own-crop OKS, 종별 ΔAP/ΔOKS bootstrap CI 추가. `--pooled`로 이전 방식 사용 가능 |
| `tools/compression_cost.py` | 추가 | matrix 실행의 단계별 시간(특징 수집, 공통 OFP, Taylor, A3)을 분해해 기준별 단독 실행 시간 재구성 |
| `tools/keypoint_similarity.py` | 추가 | keypoint별 OKS 항의 baseline 대비 차이와 bootstrap CI, 그림과 CSV |
| `tools/qualitative.py` | 추가 | 정해진 규칙으로 test 개체를 골라 정성적 예시 그림 생성 |
| `tools/tests/test_tools.py` | 추가 | 종별 평균 AP, pooled와의 일치(단일 종), pkl replay, 종별 출력, 시간 분해 검사 |
| `docs/nuwa_experiments/final_families/make_figures.py` | 추가 | 아래 결과 수치로 보고서 그림 3개(ΔAP, 종별 손실, 압축 시간) 생성 |

`ap10k_eval.py`의 종별 평균 AP는 4종 합성 데이터에서 pycocotools COCOeval(AP-10K sigma)과 AP, AR이 소수점 여섯째 자리까지 일치하는 것을 확인했습니다. 실제 실험에서도 `evaluate`가 출력한 공식 AP와 정확히 같습니다.

검사 실행:

```bat
python -m unittest discover -s tools/tests -v
```

## 실행 순서 (Windows cmd, 프로젝트 root)

```bat
conda activate nuwa_gpu
set B=outputs\horse_base\comparison\models\baseline.pth

rem 1. 종별 val subset과 test annotation
python main.py prepare --species dog fox wolf
python main.py prepare --species antelope "argali sheep" bison buffalo cow sheep
python tools\make_species_test_split.py --species dog fox wolf
python tools\make_species_test_split.py --species antelope "argali sheep" bison buffalo cow sheep

rem 2. 압축과 val 평가 (SKP 없이 기본 모델에서 시작)
python -m nuwa.experiments.run_ranking_matrix --base-checkpoint %B% --species dog fox wolf --variants activation taylor obs taylor_obs --out-dir outputs\final\canidae --evaluate
python -m nuwa.experiments.run_ranking_matrix --base-checkpoint %B% --species antelope "argali sheep" bison buffalo cow sheep --variants activation taylor obs taylor_obs --out-dir outputs\final\bovidae --evaluate

rem 3. test 평가 (과마다 baseline과 네 모델)
set O=outputs\final\canidae
python main.py evaluate --checkpoint %B% --species dog fox wolf --split test --out-dir %O%\evaluation_test\baseline
for %M in (activation taylor obs taylor_obs) do python main.py evaluate --checkpoint %O%\%M\edge.pth --species dog fox wolf --split test --out-dir %O%\evaluation_test\%M
rem Bovidae도 같은 방식 (O=outputs\final\bovidae, 종 목록만 변경)

rem 4. 통계 분석 (과마다 NuWa-OFP 기준, Taylor 기준)
set G=data\ap-10k\annotations\species\dog__fox__wolf\ap10k-test-split1.json
set E=%O%\evaluation_test
set M=baseline=%E%\baseline activation=%E%\activation taylor=%E%\taylor obs=%E%\obs taylor_obs=%E%\taylor_obs
python tools\analyze_eval.py --gt %G% --models %M% --reference activation > %O%\analysis_test_vs_nuwa.txt
python tools\analyze_eval.py --gt %G% --models %M% --reference taylor > %O%\analysis_test_vs_taylor.txt

rem 5. 압축 시간, keypoint 분석, 정성적 예시
python tools\compression_cost.py outputs\final\canidae outputs\final\bovidae
set CG=data\ap-10k\annotations\species\dog__fox__wolf\ap10k-test-split1.json
set BG=data\ap-10k\annotations\species\antelope__argali_sheep__bison__buffalo__cow__sheep\ap10k-test-split1.json
python tools\keypoint_similarity.py --family Canidae %CG% outputs\final\canidae\evaluation_test --family Bovidae %BG% outputs\final\bovidae\evaluation_test --out outputs\final\fig_keypoints
python tools\qualitative.py --family Canidae %CG% outputs\final\canidae\evaluation_test --family Bovidae %BG% outputs\final\bovidae\evaluation_test --cases recovered taylor --out outputs\final\fig_qualitative
```

`.bat` 파일에 넣을 때는 `for` 문의 `%M`을 `%%M`으로 바꿉니다.

## 결과 (test, 공식 AP)

| 모델 | Canidae AP | AR | OKS | Bovidae AP | AR | OKS |
|---|---|---|---|---|---|---|
| Baseline | 79.22 | 81.50 | 0.880 | 83.65 | 85.92 | 0.898 |
| NuWa-OFP | 65.79 | 68.83 | 0.797 | 75.00 | 77.89 | 0.846 |
| Taylor | 74.87 | 77.53 | 0.854 | 81.32 | 84.01 | 0.885 |
| A3 | 73.38 | 76.24 | 0.844 | 81.07 | 83.68 | 0.882 |
| Taylor+A3 | 75.02 | 77.53 | 0.852 | 81.46 | 84.15 | 0.888 |

| 비교 (ΔAP, 95% CI) | Canidae | Bovidae |
|---|---|---|
| Taylor − NuWa-OFP | +9.08 [7.01, 11.06] | +6.32 [4.79, 7.80] |
| A3 − NuWa-OFP | +7.59 [5.25, 9.85] | +6.07 [4.48, 7.66] |
| A3 − Taylor | −1.50 [−2.92, +0.01] | −0.24 [−1.10, +0.59] |
| A3 − Taylor (ΔOKS) | −0.011 [−0.018, −0.003] | −0.004 [−0.008, +0.001] |
| Taylor+A3 − Taylor | +0.14 [−0.87, +1.17] | +0.14 [−0.51, +0.84] |
| Baseline − Taylor | +4.35 [2.75, 5.86] | +2.34 [1.19, 3.48] |

- 두 기준 모두 두 과에서 NuWa-OFP보다 유의하게 낫습니다.
- Bovidae에서는 A3와 Taylor가 구별되지 않습니다. Canidae에서는 A3가 OKS 기준으로 유의하게 낮고, 그 차이는 dog에 몰려 있습니다(−3.15 AP [−4.70, −1.41]).
- Taylor+A3는 두 과 모두에서 Taylor와 유의한 차이가 없습니다(결합은 음성 결과).
- NMS를 끄면 AP가 최대 0.15 바뀌고, 이미지 한 장을 빼서 AP가 1점 넘게 바뀌는 경우는 없습니다.

압축 시간(단독 실행으로 재구성, 1회 측정):

| 모델 | Canidae | Bovidae |
|---|---|---|
| NuWa-OFP | 338 s (1.00×) | 236 s (1.00×) |
| Taylor | 394 s (1.16×) | 298 s (1.26×) |
| A3 | 695 s (2.05×) | 429 s (1.82×) |
| Taylor+A3 | 750 s (2.22×) | 492 s (2.09×) |

A3의 순위 계산은 CPU에서 float64로 실행되어 가장 오래 걸립니다. A3의 장점은 label과 backward가 필요 없다는 점이고, 속도는 아닙니다.

## 한계

- CI는 test 이미지 표본의 변동만 반영합니다. 압축 seed는 하나만 사용했습니다.
- AP-10K split 1만 사용했습니다.
- 종별 비교는 다중 비교 보정을 하지 않았으므로 기술적 관찰로만 해석합니다.
- 시간은 노트북에서 한 번씩 측정한 값이라 자릿수 수준의 비교로만 씁니다.
