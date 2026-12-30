# VRAMLift

[English](README.md) · [실험 재현 방법](docs/benchmark.md) · [Muse Colab](https://colab.research.google.com/github/leemg1476/vramlift/blob/main/notebooks/VRAMLift.ipynb)

## 모델별 지원 범위

| 모델 | 적용 대상 | 검증 범위 |
|---|---|---|
| [Muse-Glimmer 1.5 30B](docs/benchmark.md) | Strata Glimmer | T4의 VRAM을 12 GiB로 제한한 28개 질문 비교 |
| [Qwen4-35B-A3B](qwen4/README.ko.md) | Strata `q4_lite`, UD-Q4_K_M + UD-IQ4_XS | 형식별 40개 층, 전문가 122개, CPU에서 출력 1,499,136개 비트 일치. [RTX 3060의 UD-IQ4_XS 실측](results/qwen4-35b-a3b/RTX3060.md) |

Qwen4는 기본 전문가 슬롯을 공유하거나 별도 캐시를 사용할 수 있습니다. 원본 값을 보존하면서 표본의 gate·up 저장량을 UD-Q4_K_M에서 **2.36%**, UD-IQ4_XS에서 **0.74%** 줄였습니다. [Windows용 앱과 사용법](qwen4/windows/) [Qwen4 CUDA 검증 노트북](https://colab.research.google.com/github/leemg1476/vramlift/blob/main/notebooks/Qwen4.ipynb)

[RTX 3060 r5b 실험](results/qwen4-35b-a3b/RTX3060-r5b.md)에서는 양쪽의 기본 GPU 슬롯 4,352개와 CPU·GPU 담당 전문가를 같게 유지했습니다. SD 없이 네 문항에서 다음 토큰 선택이 **2,048/2,048개** 일치했습니다. 디코딩은 **42.40 → 47.45토큰/초(+11.91%)**, 원본 재전송과 전송 버퍼를 포함한 전문가 가중치의 논리적 호스트 읽기 절감률은 **62.98%**였습니다. 네 문항 중 3개에서 속도가 올랐습니다. 전체 모델의 물리적 DRAM 읽기량은 측정하지 않았습니다. [이전 r4 비교](results/qwen4-35b-a3b/RTX3060-r4.md)

## Muse-Glimmer 1.5 30B

VRAMLift는 GPU에 있는 가중치를 무손실 압축하고, 확보한 공간에 CPU가 맡던 가중치 일부를 올리는 [Strata Glimmer](https://github.com/Niko1221/Strata/tree/464a7bde8c67caf98a65a971fa8bc9856720941c/engine/src/glimmer) 실험용 패치입니다. 기존 52층 구조와 양자화된 가중치 값을 유지합니다.

## Muse 측정 결과

Colab Tesla T4 한 대의 VRAM을 12 GiB로 제한하고 원본과 수정본을 순서대로 실행했습니다. Muse-Glimmer 1.5 30B INT4 Q4_K 모델에서 한 번에 요청 하나를 처리했고 추측 디코딩은 껐습니다.

| 항목 | Strata 원본 | VRAMLift |
|---|---:|---:|
| 디코딩 처리량 | 초당 1.170토큰 | **초당 2.267토큰** |
| 디코딩 1,436개 위치의 소요 시간 | 1,227.87초 | **633.42초** |
| 토큰당 시스템 RAM 가중치 읽기 대상 | 3,605.75 MB | **1,712.99 MB** |
| 프로세스 VRAM 최고 관측값 | 11,364 MiB | 11,728 MiB |

28문항 모두 생성한 토큰열 전체가 일치했고, 디코딩 처리량은 **1.94배**, 프리필을 합친 처리량은 **1.44배**가 됐습니다. 평가 기준은 동일한 모델의 다음 토큰 선택 일치율입니다. 다른 질문이나 장비에서 같은 결과가 보장되지는 않습니다.

가중치 읽기 대상은 **52.49%** 줄었습니다. CPU 연산에 필요한 가중치 코드와 계수, 임베딩 한 행을 합친 값입니다. 물리 DRAM 버스 전송량은 측정하지 못했습니다. 같은 상한 안에서 수정본의 VRAM 최고 관측값은 364 MiB 증가했습니다.

[문항별 결과](results/t4-12g/questions.csv) · [52개 층 배치](results/t4-12g/layers.csv) · [원본 실행 기록](results/t4-12g/stock28) · [수정본 실행 기록](results/t4-12g/combo28)

## Muse 절감 원리

- GPU의 FFN 가중치를 [가역 압축](src/lossless.cuh)해 약 1,286 MiB를 확보합니다. 이 중 약 214 MiB는 복원 작업 공간입니다.
- CPU 담당 1,254개 그룹 가운데 850개의 [gate·up 계산](src/combo.cu)을 GPU로 옮깁니다. 중간 활성값 계산과 CPU 담당 down 연산은 유지합니다.
- [CPU 커널](src/combo_host.cpp)은 블록별 계수를 16바이트에서 5바이트로 줄이고 양자화된 입력이 정확히 0인 열을 건너뜁니다.

이 구현은 해당 GGUF의 반복 계수 규칙을 사용합니다. 일반 Q4_K 모델이나 RTX 3060에서의 성능은 별도 검증이 필요합니다.

## GPU 없이 검산하기

Python 3.11 이상에서 실행합니다. 검산에는 모델 다운로드나 외부 패키지가 필요 없습니다.

```bash
git clone https://github.com/leemg1476/vramlift.git
cd vramlift
python bench/verify.py
python -m unittest discover -s tests
```

## GPU로 다시 실행하기

새 Colab T4 런타임에서 [노트북](notebooks/VRAMLift.ipynb)을 엽니다. 기본 설정은 2문항이며 `all`을 선택하면 28문항 전체를 실행합니다. 모델 파일은 약 15.69 GB입니다.

## 라이선스

VRAMLift는 [MIT 라이선스](LICENSE)로 배포합니다.

[Strata 원본 라이선스](third_party/Strata-LICENSE)와 [실험 세부 조건](docs/benchmark.md)을 확인할 수 있습니다.
