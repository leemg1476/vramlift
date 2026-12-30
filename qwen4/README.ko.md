# Qwen4-35B-A3B용 VRAMLift

[English](README.md) · [Colab 검증 노트북](https://colab.research.google.com/github/leemg1476/vramlift/blob/main/notebooks/Qwen4.ipynb) · [40개 층별 결과](../results/qwen4-35b-a3b/host.csv)

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)의 [Unsloth UD-Q4_K_M](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda/UD-Q4_K_M)과 [UD-IQ4_XS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda/UD-IQ4_XS) 가중치를 [Strata의 `q4_lite` 엔진](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/docs/QWEN4_35B.md)에서 처리하는 실험용 패치입니다. 텍스트 모델의 40개 층을 대상으로 하며 라우터가 고른 8개 전문가, 공유 전문가, 모델 구조와 양자화 값을 그대로 유지합니다.

**검증 범위**

양자화 형식별로 실제 전문가 122개의 가중치와 합성 입력으로 CPU 검증을 마쳤습니다. CUDA 커널은 T4와 RTX 3060에 해당하는 SM 7.5와 SM 8.6으로 컴파일했습니다. UD-IQ4_XS는 [RTX 3060에서 실측](../results/qwen4-35b-a3b/RTX3060.md)했습니다. 다음 토큰 일치율, 디코딩 속도와 CPU가 맡은 전문가의 논리적 읽기량을 기록했습니다. 전체 모델의 DRAM 트래픽과 UD-Q4_K_M의 GPU 성능은 미측정입니다. 프로젝트 첫 화면의 T4 성능 수치는 Muse-Glimmer에서 측정한 값입니다.

[RTX 3060 r5b 실험](../results/qwen4-35b-a3b/RTX3060-r5b.md)에서는 양쪽의 기본 GPU 슬롯 4,352개와 CPU·GPU 담당 전문가를 같게 유지했습니다. SD 없이 네 문항에서 다음 토큰 선택이 **2,048/2,048개** 일치했습니다. 디코딩은 **42.40 → 47.45토큰/초(+11.91%)**, 원본 재전송과 전송 버퍼를 포함한 전문가 가중치의 논리적 호스트 읽기 절감률은 **62.98%**였습니다. 네 문항 중 3개에서 속도가 올랐습니다. 전체 모델의 물리적 DRAM 읽기량은 측정하지 않았습니다. [이전 r4 비교](../results/qwen4-35b-a3b/RTX3060-r4.md)

## Windows에서 UD-IQ4_XS 사용

[Windows 앱](windows/README.md)에서 이미 준비된 Strata 폴더를 선택해 한국어 질문을 입력할 수 있습니다. [빠른 사용법](windows/QUICKSTART.ko.txt)에는 답변 생성, 단일 요청 비교, 결과 저장 위치가 나와 있습니다. 선택한 폴더의 40층 trunk, PLE 표, 전문가 프로필과 native pack을 읽습니다. Compact 전용 파일은 지원하지 않습니다.

[UD-IQ4_XS 표본](samples-iq4-xs.json)은 40개 층 모두 gate·up에 IQ4_XS, down에 Q4_K를 사용합니다. [Windows MSVC 측정값](../results/qwen4-35b-a3b/host-iq4-xs-msvc.csv)에서 gate·up 저장량이 135,921,664바이트에서 134,921,291바이트로 0.74% 감소했습니다. 첫 번째 합성 입력에서 강제로 열 단위 계산을 하면 down의 논리적 읽기량이 71,958,528바이트에서 59,863,040바이트로 줄었습니다. 실제 디코딩에서는 희소성에 따라 기존 커널도 사용하므로 전체 RAM 절감률은 이 수치로 알 수 없습니다.

## 기본 슬롯 공유 실험

‘기본 슬롯 공유 · 실험’은 Strata의 4,352개 기본 슬롯과 CPU·GPU의 담당 전문가를 그대로 유지합니다. 프리필이 끝나면 CPU가 이전 토큰에서 선택한 전문가의 빈도를 누적합니다. RAM 원본이 고정되어 있고 GPU에서 읽을 수 있는 슬롯 가운데 사용 횟수가 가장 적은 위치에 CPU용 패널을 넣습니다. 기본 공유 한도는 2,912 MiB로 최대 1,792개입니다. 별도의 전문가 가중치 공간을 할당하지 않으며 디렉터리와 작업용 버퍼는 사용합니다.

r5b에서는 Q8_K 블록의 스케일에 영향을 주는 최댓값을 다시 계산합니다. 256개 중 절댓값이 가장 큰 원소의 SiLU 계산에서만 지수함수를 배정밀도로 구해 단정밀도로 반올림합니다. CPU에서 양자화한 중간값과 GPU 값이 다르면 해당 down을 CPU에서 계산합니다.

원래 슬롯의 전문가가 다시 필요하면 Strata의 전송용 버퍼로 원본을 읽어 기존 GPU 커널을 실행합니다. 이 전송이 빈번하면 느려질 수 있습니다. 공유 모드의 읽기량에는 원본 재전송과 등록용 버퍼 읽기를 포함합니다. 실제 GPU 전송 횟수가 CPU에서 집계한 횟수와 일치하는지 검사합니다.

CLI에서 `--shared-slots --slots 4352 --mib 2912 --control`을 사용하면 보조 캐시 유형과 재현 모드를 자동으로 선택합니다. 내부 설정은 `VRAMLIFT_QWEN4_SHARE=1`입니다. 연속적인 IQ4_XS/Q4_K 형식의 RAM 원본, 단일 GPU, 고정 배치, 단일 요청에 한해 지원합니다. 아래의 별도 캐시 실험은 [r4 결과](../results/qwen4-35b-a3b/RTX3060-r4.md)를 참조하세요.

## 동작 원리

1. Strata의 기본 GPU 캐시가 처리하는 전문가는 그대로 둡니다. 단일 토큰 처리 중 CPU가 맡은 전문가의 방문 횟수를 층과 전문가 번호별로 셉니다.
2. 무손실 압축 모드에서 같은 전문가가 기본 세 번 선택되면 CPU 작업 스레드가 gate·up을 무손실 압축하고 검산합니다. 부동소수점 계수의 상위 바이트를 묶고, 양자화 코드의 분포에 따라 두 가지 rANS 확률표를 사용합니다. 압축하면 더 커지는 행은 원본으로 둡니다.
3. 새 가중치의 전송은 토큰과 토큰 사이에 처리합니다. [CUDA 그래프](device.cu)에서 Strata가 CPU에 작업을 알리기 전에 gate·up을 계산합니다. CPU는 전문가 번호, 메모리 위치, Q8_K 입력이 같은지 확인합니다. GPU에 올라간 행은 [CUDA 커널](device.cuh)이 압축을 풀면서 연산합니다. Strata AVX2의 정수 부분합, 부호 처리, FMA 순서와 최종 덧셈 순서를 따릅니다. CPU가 SiLU와 곱셈을 적용한 뒤 Strata가 원래 방식대로 Q8_K로 양자화합니다.
4. GPU down을 끄면 양자화한 512개 입력 중 0이 아닌 값이 기본 64개 이하이면 다음 캐시 적중 시 해당 전문가의 down 가중치를 열 단위로 준비합니다. [AVX2 커널](down.cpp)이 값이 정확히 0인 열의 읽기를 건너뜁니다. 입력이 조밀하면 기존 Strata 커널을 씁니다.
5. 각 전문가의 최적화 경로를 처음 사용할 때 원본과 대조합니다. 오차가 있으면 해당 출력을 복구하고 최적화 경로를 끕니다. `VRAMLIFT_QWEN4_CHECK=1`을 지정하면 매번 대조합니다.
6. UD-IQ4_XS 전용 `--gpu-down`은 gate·up의 IQ4_XS와 down의 Q4_K를 재양자화 없이 보관합니다. GPU가 SiLU와 Q8_K 양자화, down 투영까지 계산합니다. CPU가 양자화한 중간값과 GPU의 값이 다르면 해당 down은 CPU가 계산합니다. 전문가별로 처음 재사용한 down 출력과 검증 실행의 모든 재사용 출력을 CPU와 대조합니다.

추가 GPU 공간은 Strata가 `--expert-cache auto` 크기를 계산하기 전에 예약합니다. 기존 전체 전문가 캐시의 저장 형식은 유지되며, 예약한 만큼 그 캐시에 담을 수 있는 전문가 수가 줄어들 수 있습니다. 반복 사용이 드문 요청은 준비 비용을 회수하지 못할 수 있습니다.

Windows r4 앱의 첫 비교는 기본 슬롯 수를 고정합니다. VRAMLift 쪽이 보조 캐시를 추가로 사용합니다. 두 번째 비교는 보조 캐시를 전부 기본 슬롯으로 바꾼 Strata와 대조합니다. 두 기준의 CPU와 GPU 연산 배치가 달라질 수 있으므로 일치율을 각각 기록합니다.

## UD-Q4_K_M 가중치로 확인한 결과

| 층 | Gate·up | Down | 전문가 수 | 원래 gate·up | 압축 후 | 절감률 |
|---|---|---|---:|---:|---:|---:|
| 0–7 | IQ4_XS | Q5_K | 28 | 31,195,136 B | 30,900,830 B | 0.94% |
| 8–31 | Q4_K | Q5_K | 66 | 77,856,768 B | 75,621,446 B | 2.87% |
| 32–39 | Q5_K | Q6_K | 28 | 40,370,176 B | 39,375,901 B | 2.46% |
| **합계** | | | **122** | **149,422,080 B** | **145,898,177 B** | **2.36%** |

층 0·7·8·19·31·32·39에서 앞의 8개 전문가를, 나머지 층에서는 앞의 2개를 골랐습니다. 이 표본은 실제 질문의 라우팅 분포를 나타내지 않습니다. [표본 명세](samples.json)에 첫 번째 GGUF 파일의 버전, 구간과 해시를 기록했습니다. 저장소에 가중치를 포함하지 않습니다.

- Gate·up 원본 149,422,080바이트를 복원해 일치 여부를 확인했습니다. 압축 후 크기에는 행 위치 정보가 들어갑니다. GPU 작업 버퍼와 배치 정렬용 여유 공간은 제외했습니다.
- 합성 입력 4종에서 gate·up 출력 499,712개와 down 출력 999,424개가 Strata AVX2 출력과 비트 단위로 일치했습니다. GPU 연산 순서는 CPU에서 같은 소스 코드로 재현했습니다.
- 첫 번째 합성 입력에서 모든 down에 열 단위 방식을 강제로 적용하면 논리적 읽기량은 91,848,704바이트에서 74,906,112바이트로 줄었습니다. 이 계산은 중복 타일 읽기, 초기 변환 비용, 다른 가중치와 물리적 DRAM 전송량을 포함하지 않습니다. 실제 실행에서는 입력의 희소도에 따라 원래 커널도 사용합니다.

## 실행 방법

[빌드 및 비교 명령 전체](README.md#reproduce-on-a-cpu)는 VRAMLift 저장소 루트에서 실행합니다. Linux x86-64, AVX2·FMA·F16C, GCC 13 이상과 Python 3.11 이상을 권장합니다. CUDA 빌드에는 CMake 3.24 이상, Ninja와 cuBLAS가 포함된 CUDA 툴킷이 필요합니다.

1. [CPU 재현](README.md#reproduce-on-a-cpu)은 총 241,270,784바이트를 120개 구간으로 나눠 검증합니다. 첫 번째 GGUF가 있으면 `--download` 대신 `--gguf 파일경로`를 지정합니다.
2. [엔진 빌드](README.md#build-the-patched-engine-and-cuda-checks)에서 T4는 `-DCMAKE_CUDA_ARCHITECTURES=75`, RTX 3060은 `86`을 지정합니다. `vramlift_pool`은 오류 복구를 확인하려고 마지막에 의도적으로 잘못된 값을 한 번 넣습니다. `vramlift_cuda`는 실제 GPU가 있어야 통과합니다.
3. [전체 모델 비교](README.md#run-a-full-model-comparison)에는 GGUF 두 조각과 Qwen4로 토큰화한 입력 파일이 필요합니다. `compare.py`는 최적화를 끈 실행과 켠 실행의 속도 및 자유 생성 결과를 비교합니다. 세 번째 실행은 원본 토큰을 따라가며 같은 문맥에서 다음 토큰이 일치하는지 셉니다.
4. 이 버전의 Strata는 실행 시 `--spec 2` 이상의 창 크기를 요구합니다. 비교 도구는 초안 모델과 반복 구문 예측을 끄고, 실제 실행 기록에서 한 번에 한 토큰만 처리했는지 검사합니다. 최적화 경로가 한 번도 실행되지 않은 경우도 실패로 판정합니다.

전용 15,360 MiB T4에서만 `--t4-12g`로 모든 실행에 12 GiB 제한을 적용할 수 있습니다. 실제 12 GiB 그래픽카드에서는 이 옵션을 생략합니다. `--mib 128`은 전체 GPU 한도 안에서 gate·up 전용으로 128 MiB를 예약한다는 뜻입니다.

비교 도구의 `--slots`로 모든 실행의 기본 GPU 슬롯 수를 고정합니다. GPU 메모리에 모델과 캐시가 모두 들어갈 수 있도록 조절하세요. `--workers`로 CPU 작업자 수를 지정하고, `--direct`로 IQ4_XS 압축을 끈 경로를 시험할 수 있습니다. 실행별 슬롯 수나 출력 길이가 다르면 비교를 중단합니다.

`--repeatable`을 추가하면 Windows 앱처럼 Strata 재현 모드를 사용합니다. 입력 단계에서 CPU 분담을 끄고, 기본 GPU 캐시에 없는 전문가를 CPU가 맡습니다. `--control`을 함께 쓰면 검증이 끝난 뒤 기본 Strata를 새 프로세스에서 한 번 더 실행합니다. `baseline_sequence_equal`로 두 기준 출력의 일치 여부를 확인하세요. 마지막 대조 시간은 속도 배수에 넣지 않습니다.

UD-IQ4_XS에서 `--equal-iq4-budget`을 추가하면 전문가 캐시의 총 바이트를 맞춘 두 번째 Strata 기준을 측정합니다. `--slots`와 함께 `--mib`에 13의 배수를 지정하세요. 예를 들어 `--slots 4096 --mib 416 --direct --repeatable --control --equal-iq4-budget`은 4,352개 슬롯을 가진 Strata와 추가로 대조합니다. 양쪽 전문가 캐시에 7,072 MiB씩 배정합니다. 전체 프로세스의 VRAM 사용량은 달라질 수 있습니다. 기본 슬롯을 바꾸면 CPU와 GPU의 연산 배분도 바뀌므로 두 번째 기준이 만든 토큰을 새로 재생하고 결과를 `comparison.json`의 `equal_iq4_budget`에 구분해 저장합니다. Windows r4 앱의 기본값은 `--slots 3104 --mib 2028 --gpu-down --repeatable --equal-iq4-budget --after 3 --control --workers 5 --max-new 512 --context 2048 --prefill 128 --reserve-mib 1024`에 해당합니다. 명령행 도구는 반복 대조 시 큰 기준도 다시 실행합니다. 앱에서는 첫 번째 기준만 반복합니다.

## 조정 항목

| 환경 변수 | 기본값 | 의미 |
|---|---:|---|
| `VRAMLIFT_QWEN4_MIB` | 0 | 0이면 비활성화, 활성화 시 최소 2 MiB |
| `VRAMLIFT_QWEN4_DOWN_MIB` | GPU 예산의 절반 | CPU의 열 단위 down 캐시 한도, 0이면 끔 |
| `VRAMLIFT_QWEN4_DIRECT` | 0 | 1이면 IQ4_XS 코드를 네 행씩 재배치한 뒤 추가 압축 없이 DP4A로 계산 |
| `VRAMLIFT_QWEN4_GPU_DOWN` | 0 | 1이면 원본 IQ4_XS 모드에서 Q4_K down도 같은 GPU 예산에 포함 |
| `VRAMLIFT_QWEN4_AFTER` | 3 | 압축을 요청할 때까지 CPU에서 선택된 횟수 |
| `VRAMLIFT_QWEN4_MAX_ACTIVE` | 64 | 열 단위 커널을 쓸 때 허용할 0이 아닌 입력의 최대 개수 |
| `VRAMLIFT_QWEN4_CHECK` | 0 | 1이면 최적화한 연산을 매번 원본과 대조 |
| `VRAMLIFT_QWEN4_SYNC` | 0 | 1이면 진단을 위해 요청 스레드에서 압축 |
| `VRAMLIFT_QWEN4_ACCOUNT` | 0 | 1이면 비교 대상 CPU 전문가의 논리적 가중치 읽기량을 기록 |

`comparison.json`의 읽기량은 CPU로 배정된 전문가의 gate·up·down에 한정합니다. 캐시 등록용 원본 복사, 검산과 경계 타일의 중복 읽기를 반영합니다. 공유 전문가와 다른 레이어, 기본 GPU 캐시 채우기, 임시 버퍼, 미리 읽기와 실제 메모리 버스 트래픽은 제외합니다. 별도 원본 실행 파일을 `--stock`으로 지정하면 원본에 같은 계측 코드가 없어 읽기량 비교는 생략합니다.

[MIT 라이선스](../LICENSE) · [Strata 저작권 고지](../third_party/Strata-LICENSE). 모델 가중치에는 배포자의 이용 조건이 적용됩니다.
