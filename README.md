# SNU AI Challenge — Text-guided Video Frame Ordering

> 뒤섞인 비디오 프레임 4장을 텍스트 설명에 맞는 시간 순서로 되돌리는 대회. Qwen3-VL-8B를 QLoRA로 미세조정하고 문장 유형별 증강과 순열 TTA를 더해 최종 130팀 중 25위.

| 기간 | 형태 | 팀 | 성적 |
|---|---|---|---|
| 2026.07–09 | SNU AI Challenge | 팀 프로젝트 | Private 0.86991 · 최종 130팀 중 25위 |

## 문제

뒤섞인 비디오 프레임 4장과 그 영상을 설명하는 문장이 주어지면, 프레임의 원래 시간 순서를 맞혀야 한다. 평가는 **Exact Match Accuracy**로, 네 장의 순서가 모두 맞아야 정답이고 부분 점수는 없다.

제약도 강했다. 검증 서버는 단일 RTX 3090(24GB)에 인터넷이 차단되어 있고, 여러 모델이나 체크포인트를 섞는 앙상블은 금지다. 정확도 외에 자원 효율과 구축 비용도 평가 대상이라, 단일 모델을 가볍게 잘 학습시키는 것이 핵심이었다.

## 결과

- **Private 0.86991** (최종 130팀 중 25위) / Public 0.88307 (팀 최고 Public 0.88830)
- 최종 시스템: Qwen3-VL-8B (NF4 4bit QLoRA) + `v5_reorder` 프롬프트 + 문장 4유형 차등 증강 + 하드 셔플 + 우도 K=4 순열 TTA
- 수치의 근거는 `outputs_evidence/`에 있다.
  - `experiments.csv`: 전 실험 이력 및 리더보드/Holdout 측정 원장
  - `submission_diff_by_type.csv`: 977 vs 1488 step 및 유형별 분석 수치

## 접근 방법

1. **문장 구조 분석**: gemma로 학습 문장 전량에 구조 라벨을 붙이고, 문장을 4유형(sparse/dense × 카메라 단서 유무)으로 나눠 유형별 정확도를 측정했다.
2. **프롬프트**: 구조를 바꾼 프롬프트 15종을 실험했다. 역할 부여나 스토리텔링 문구는 효과가 없었고, 문장 위치를 옮긴 `v5_reorder`만 성능을 올렸다. CoT(분석 후 답) 계열은 성능을 떨어뜨려 기각했다.
3. **미세조정**: Qwen3-VL-8B를 4bit QLoRA로 학습했다(Kaggle T4×2, 약 11시간). 문장 유형별로 비중을 달리한 증강과 하드 셔플을 적용했다.
4. **추론**: 우도 K=4 순열 TTA로 최종 순서를 정한다.
5. **기각한 시도**: Depth·객체 검출로 얻은 이미지 물리 정보를 힌트로 주는 방식은 효과가 없어 제외했다. 근거는 `docs/01_data_preprocessing/_rejected_image_physics/`에 남겼다.

설계 근거와 실험 기록은 [docs/](docs/)에 보고서 파트별로 정리되어 있다.

## 기술 스택

Python · PyTorch · Transformers · PEFT(QLoRA) · bitsandbytes(4bit NF4) · Qwen3-VL-8B · Kaggle

## 폴더 구조

* `final_code/`: 제출 파이프라인 진입점 및 상대 경로 실행 스크립트
* `outputs_evidence/`: 보고서 서술 및 수치 재현 근거 원장 CSV
* `scripts/`: 실험 및 정밀 분석 인프라 스크립트
* `eda/`: 탐색적 데이터 분석(EDA) 아카이브
* `kaggle/`: Kaggle 세션 실행 원본 파일
* `docs/`: 프로젝트 보고서 및 팀 설계 문서
* `weights/`: 최종 LoRA 어댑터 가중치 (`adapter_8b_final`) — 저장소 미포함
* `aux/`: 학습 및 증강 보조 자료 (`aug_weights_exp16.csv`, `snu_clip_features.csv`, `holdout_300.csv`) — 저장소 미포함

## 실행 방법

### 환경

* **OS / GPU**: (개발) Windows 11 · RTX 5060 8GB, (학습) Kaggle T4×2, (검증/실행 대상) RTX 3090 24GB · CUDA 12.4
* **Python / 라이브러리**: Python 3.10+ / `requirements.txt` (transformers==5.13.0 등 버전 고정)

```bash
pip install -r requirements.txt
```

추론 및 평가 코드는 오프라인 환경에서도 실행 가능하며 런타임 pip install이 없다.

### 데이터 배치

데이터는 프로젝트 루트의 `./data/` 경로에 둔다.

```
./data/
├── train.csv
├── test.csv
├── train/
└── test/
```

### 모델 가중치

* **베이스 모델 (`Qwen3-VL-8B-Instruct`)**: 스크립트로 내려받거나 HuggingFace Hub의 [Qwen/Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)를 쓴다.
  ```bash
  python final_code/download_weights.py --out-dir ./models/Qwen3-VL-8B-Instruct
  ```
* **LoRA 어댑터 (최종)**: `weights/adapter_8b_final/` 경로를 쓴다. 저장소에는 들어 있지 않으므로 아래 학습을 먼저 돌려 만들어야 한다.
* **오프라인 실행 시**: 가중치를 내려받은 뒤 `HF_HUB_OFFLINE=1` 환경 변수를 설정하면 인터넷 연결 없이 추론할 수 있다.

### 학습

1. **전처리 준비**: Gemma 라벨 및 aux 데이터세트를 기반으로 `aug_weights` 준비 (산출물 `./aux/`는 저장소 미포함)
2. **학습 실행**:
   ```bash
   python final_code/FINAL_8B_v2.py --data ./data --aux ./aux --out ./weights/adapter_8b_final --ckpt ./outputs/ckpt
   ```
   Kaggle T4×2 기준 약 11시간, 1,488 steps / step 977 체크포인트 최적.

### 추론

단일 RTX 3090 (24GB VRAM) 기준, 제출용 추론 실행:

```bash
python final_code/INFER_ONLY_K4.py --data ./data --adapter ./weights/adapter_8b_final --out ./outputs/submission.csv
```

* **소요 시간**: test 819건 기준 약 1.5~2시간 (K=4 우도 TTA 연산 포함)
* **Greedy 모드 (빠른 검증)**:
  ```bash
  python final_code/INFER_ONLY_K4.py --no-likelihood
  ```

## 데이터 & 라이선스

- 대회 데이터와 그 가공본(보조 CSV, holdout 분할, 제출 파일, 프레임 이미지)은 저장소에 포함하지 않는다.
- 최종 LoRA 어댑터 가중치도 저장소에 포함하지 않는다.
- 노트북은 출력을 비운 상태다.
