# CLintPred — clearance_ft

화합물 구조와 단백질 정보를 이용한 내재 청소율(간 효소가 약물을 제거하는 능력) 예측.
PyTorch 모델과 Hugging Face `Trainer`(학습·평가 실행 도구) 사용; PyTorch Lightning 의존성 제거.

## 실행 환경

- 사용 환경: `conda create -n clearance python=3.12 -y && conda activate clearance` (`/home/dev/miniconda3/envs/clearance/bin/python`, Python 3.12).
- PyTorch `2.9.1+cu126`, Transformers `5.5.0`, Accelerate `1.13.0`; 패키지 목록은 `requirement.txt`.
- 검증 장치: NVIDIA RTX A6000, 드라이버 `580.126.09`의 CUDA 표시 `13.0` (이전 `535.288.01`/CUDA `12.2` 환경에서도 검증됨).
- PyTorch 내장 CUDA(그래픽 처리 장치용 계산 환경)는 **12.6**이며 12.2로 빌드한 패키지가 아님. NVIDIA의 CUDA 12.x 버전 간 호환 기능을 이용하여 현재 드라이버에서 실행.
- 현재 환경에서 GPU(그래픽 처리 장치) 계산·역전파·최소 학습·평가 확인. 새 CUDA 기능이나 다른 장치까지 호환성을 보장하는 결과는 아님.
- [PyTorch 공식 설치 조합](https://pytorch.org/get-started/previous-versions/), [NVIDIA 버전 간 호환 안내](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html).

단독 설치 시 Python 3.12 환경에서 실행:

```bash
git clone https://github.com/hskang0906/CLintPred.git clearance_ft
cd clearance_ft
python -m pip install -r requirement.txt
```

## 구성

| 경로 | 역할 |
| --- | --- |
| `main_trainer.py` | 학습 명령 입력 |
| `main_prediction.py` | 예측 명령 입력, 기존 외부 호출 함수 제공 |
| `modules/training.py` | 학습 설정·실행·평가, 전처리, `.pt` 저장·복원·학습 재개 |
| `modules/prediction.py` | 기존 가중치 읽기, 결합값·청소율 두 단계 예측 |
| `modules/clearance.py` | 세 가지 청소율 모델 구성 |
| `modules/biomarker.py` | 약물·단백질 결합값 예측 모델 |
| `modules/models.py` | 공통 계산 층·중간값 변환·모델 출력 |
| `modules/dataloader.py` | 입력 데이터와 묶음별 길이 맞춤 |
| `config/` | 학습·예측 설정 |
| `checkpoint/` | 별도 준비 가중치와 모델 구성 |
| `utils/` | 기존 전처리·평가·그림 저장 보조 기능 |

기존 폴더 구성 유지. 기존 DataModule(학습 단계별 데이터 관리 객체)은 입력 데이터 객체와 Trainer의 데이터 읽기 기능으로 대체.

## 청소율 모델

- [논문](https://doi.org/10.1016/j.cmpb.2026.109456)에서 회귀 성능이 가장 높은 조건은 데이터 증강을 적용한 MLP(다층 신경망)와 DTI + LogP/Fup 조합.
- [Lightning 구현](https://github.com/hskang0906/CLintPred/blob/24bc13c/modules/clearance.py#L52-L68)에서 DTI는 추론 전용. 분자와 각 효소의 결합값을 하나씩 계산해 총 23개 생성.
- 청소율 모델의 BERT가 각 결합값과 선택한 물성을 위치별 768차원 벡터로 변환. 이 벡터들의 평균과 별도 ChemBERTa의 분자 대표 벡터를 연결. MLP 입력 1,536 → 512 → 256 → 32 → 청소율 1개. 청소율 모델의 두 BERT와 MLP가 학습 대상.
- 기본 `feature_type=default`는 SMILES만 받아 결합값 23개 사용. 논문 조건은 학습 설정에서 `feature_type=features`, `model_type=mlp`, `augmentation=true`, 별도 `output_dir` 사용. 결합값 뒤에 `logP`(지용성), `Fup`(혈장 유리분율) 순으로 연결. 학습 원본의 기존 물성 필터 적용.

## 학습

저장소 이름을 `clearance_ft`로 유지하고 상위 폴더를 Python 검색 경로에 추가.

```bash
CUDA_VISIBLE_DEVICES=5 PYTHONPATH="$(dirname "$PWD")${PYTHONPATH:+:$PYTHONPATH}" \
python -m clearance_ft.main_trainer --config config/1_config_train.json
```

- `CUDA_VISIBLE_DEVICES`: 사용할 실제 장치 번호; 설정의 `device`는 `cuda` 또는 `cpu`.
- `precision`(계산 정밀도): `fp32`, `fp16`, `bf16`. `batch_size`는 장치당 학습 입력 수, `eval_batch_size`는 장치당 평가 입력 수, `gradient_accumulation_steps`는 여러 묶음의 기울기를 모아 갱신할 횟수.
- 학습 원본: `data_folder/train_dataType/train_file` (`config/1_config_train.json` 기본값은 `train_dataType=""`, `./dataset/train.csv`); 기본 열은 `SMILES`(분자 구조 문자열), `Clint`(청소율 정답값). 추가 물성 입력은 `utils/preprocess.py`의 열 정의 참조. `--config`는 현재 작업 디렉터리 또는 `clearance_ft/` 기준 상대 경로를 모두 지원.
- 학습과 예측에서 `affinity_folder/affinity.csv` 공유. 기본 파일이 없고 이전 `affinity_*.csv` 표가 하나만 있으면 해당 표 재사용. DTI 가중치나 효소 서열 변경 시 새 `affinity_file` 지정 필요.
- SMILES 문자열이 정확히 일치하고 모든 결합값이 유효한 행만 재사용. 새 분자는 효소별로 계산한 뒤 표에 추가. 같은 이름의 UGT·SULT 1A1은 열 위치로 구분.
- `affinity_file`을 직접 지정하면 해당 파일을 읽고 갱신. 첫 열은 `SMILES`, 이후 열은 단백질 표 순서와 일치해야 하며 분자별 한 행 필요.
- 같은 분자가 학습·검증·평가에 겹치지 않도록 분리. 값의 범위를 맞추는 기준은 학습 묶음에서만 계산하고 검증·평가에 재사용. 데이터 복제는 학습 묶음에만 적용.
- 정답값은 `log1p`(값에 1을 더한 뒤 로그 계산)로 변환. 신규 학습의 `scale`은 로그 청소율과 추가 물성에 적용. DTI 결합값은 원래 값 유지. 기존 가중치는 함께 저장된 전처리 설정 적용.
- `model_type`: `mlp`(여러 층의 계산으로 값 예측), `encoder`(입력 간 관계를 종합), `decoder`(분자와 추가 입력의 관계를 계산).
- DTI 결합값과 물성값 각각을 공유 선형층으로 768차원 벡터로 변환한 뒤, 사전학습 가중치 없이 초기화한 BERT에 입력. MLP는 마지막 출력 벡터들의 평균을 SMILES 대표 벡터와 연결하고, Encoder는 모든 출력 벡터를 SMILES 대표 벡터 뒤에 연결.
- `model_settings`에서 모델 구성 변경 가능. `chem_config`·`feature_config`는 Transformers 모델 설정 사전, `initialize_pretrained`는 기존 학습 가중치로 초기화할지 지정. 뒤의 두 모델은 `num_heads`(관계 계산을 나눌 수), `num_layers`(계산 층수)도 지원.
- `config/1_config_sweep.json`은 여러 설정 후보를 기록한 참고 파일이며 직접 학습 입력은 단일 값의 `config/1_config_train.json` 사용.

학습 재개:

```bash
CUDA_VISIBLE_DEVICES=5 PYTHONPATH="$(dirname "$PWD")${PYTHONPATH:+:$PYTHONPATH}" \
python -m clearance_ft.main_trainer --config config/1_config_train.json \
  --resume_from_checkpoint results/clearance_dti/checkpoint-1340
```

## 저장 형식

- 학습 중 저장: `output_dir/checkpoint-<step>/model.pt`, `model_hparams.json`, 학습 상태·갱신 계산 상태 파일. 전체 재개에는 해당 폴더 필요.
- 최종 가중치: `output_dir/main.pt`. 검증 평균제곱오차가 가장 작은 저장본을 복원한 후 내보내기.
- 모델 구성: `main_hparams.json`. 모델 내부 구성도 포함하여 같은 형태로 다시 생성 가능.
- 전처리 기준: `preprocessing.json`. 입력 열 순서와 학습에서 계산한 변환 기준 포함.
- 결과: `predictions.csv`, `metrics.json`, 각 데이터 분리 목록, `config_snapshot.json`, `environment.json`.
- `.pt`는 `state_dict`(모델 계산에 쓰이는 가중치 목록)만 저장. 모델 객체 전체는 저장하지 않음.
- `metrics.json`의 지표는 학습용 정답의 변환 범위 기준이며 `predictions.csv`는 원래 크기로 복원한 값.

결합 예측 모델도 `modules/training.py`의 `run_training()` 사용 가능. `BiomarkerDataset`(분자·단백질 쌍 입력 객체)에 정답값을 분자 우선·단백질 순서로 제공. 저장은 같은 모듈의 `save_pt_model()` 사용.

## 예측

별도 준비 파일: `checkpoint/biomarker.pt`, `checkpoint/main.pt`, `dataset/liver_aas.csv`.
단백질 표에는 `name`, `aas`, `type` 열 필요. 가중치·모델 구성·단백질 순서의 일치 필요.

```bash
CUDA_VISIBLE_DEVICES=5 PYTHONPATH="$(dirname "$PWD")${PYTHONPATH:+:$PYTHONPATH}" \
python -m clearance_ft.main_prediction --smiles CCO --config config/0_predict.json --output_dir ./results
```

- 기본 구성은 `checkpoint/main.pt`, `checkpoint/main_hparams.json`, `checkpoint/preprocessing.json` 사용. DTI 23개를 BERT로 인코딩한 뒤 평균 벡터를 SMILES 대표 벡터와 연결해 MLP에 입력.
- 새 학습 결과 사용 시 예측 설정에 `clearance_checkpoint`, `clearance_hparams`, `preprocessing_file`을 각각 새 `main.pt`, `main_hparams.json`, `preprocessing.json` 경로로 지정.
- 필요 시 `biomarker_checkpoint`·`biomarker_hparams`도 지정. 설정 안의 상대 경로는 저장소 기준.
- 25개 입력 모델은 예측 설정도 `feature_type=features`로 지정하고 해당 학습 결과 세 파일 사용. 명령행에서 `--logp`와 `--fup`(0~1) 모두 전달. Python에서는 `run_clearance(smiles, models, logp=logp, fup=fup)` 사용.
- 기존 외부 호출 유지: `load_clearance_models()`, `run_clearance(input_smiles, preloaded_models, output_dir=None)`. `run_clearance()`는 비어 있지 않은 단일 `str` SMILES만 허용(배치/리스트 미지원).
- 레거시 `utils/plot.py`의 정적 이미지 내보내기(`kaleido==1.2.0`)는 시스템에 Chrome/Chromium 실행 파일이 있을 때 동작.
- 반환 열: `SMILES`(분자 구조 문자열), `predict`(원래 크기의 청소율 예측값), `Clint`(같은 예측값). `output_dir`를 지정하면 최근 예측의 결합값을 `clearance_affinity/pred_result.csv`에 저장.
- 입력 길이는 `chem_max`, `prot_max`를 넘으면 자르며, 각 묶음의 최대 길이에 맞춰 빈 위치 추가.

## 검증·백업 범위

- 작은 모델로 GPU 학습·평가, `.pt` 복원 후 예측 일치, 학습 재개, 두 단계 예측 경로 검증.
- `biomarker.pt`·`main.pt` 가중치 복원 및 단일 분자 GPU 예측 확인.
- 기본 가중치의 입력 수는 23개. 학습 당시 입력 수와 전처리 열 순서가 일치하는 경우에만 예측.
- 작은 모델 반복 예측의 시간과 장치 메모리 변화 확인. 전체 학습 품질·장시간 실행·메모리 부족 문제의 해결은 검증 범위에서 제외.
- 가중치·데이터셋(학습·평가 데이터)·`fedavg`·보고서·로그·결과물은 기존 `.gitignore`에 따라 백업 제외.
