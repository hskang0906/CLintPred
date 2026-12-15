## -- 학습 설정·실행·평가와 가중치 저장·복원 통합 관리 -- ##

import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from transformers import Trainer, TrainingArguments, set_seed

from clearance_ft.modules.clearance import build_clearance_model
from clearance_ft.modules.dataloader import build_tokenizer, ClearanceCollator, ClearanceDataset
from clearance_ft.utils.preprocess import load_protdata, norm_dataset


# 모델 가중치와 재생성에 필요한 설정 저장
def save_pt_model(model, directory, name="model", state_dict=None):
    ## -- 저장 위치 준비 -- ##
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    ## -- 장치에 종속되지 않는 가중치 저장 -- ##
    state = model.state_dict() if state_dict is None else state_dict

    torch.save(
        {key: value.detach().cpu() for key, value in state.items()}, directory / f"{name}.pt",
    )

    ## -- 같은 모델을 다시 만들기 위한 설정 저장 -- ##
    (directory / f"{name}_hparams.json").write_text(
        json.dumps(model.model_settings, indent=2), encoding="utf-8",
    )


## -- 기본 학습 도구의 가중치 저장 형식 교체 -- ##
class ClearanceTrainer(Trainer):
    # 가중치와 학습 실행 설정을 나누어 저장
    def _save(self, output_dir=None, state_dict=None):
        directory = Path(output_dir or self.args.output_dir)

        ## -- 모델 구성과 가중치 저장 -- ##
        save_pt_model(self.model, directory, state_dict=state_dict)

        ## -- 실행 조건을 검토할 수 있는 문서 저장 -- ##
        (directory / "training_args.json").write_text(self.args.to_json_string(), encoding="utf-8")

    # 학습 재개에 사용할 저장 가중치 복원
    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        model = self.model if model is None else model

        # 저장된 모델 객체 대신 가중치 목록만 읽기
        state = torch.load(
            Path(resume_from_checkpoint) / "model.pt", map_location="cpu",
            weights_only=True,
        )

        # 빠진 항목이나 불필요한 항목이 있으면 복원 중단
        model.load_state_dict(state, strict=True)

    # 검증 결과가 가장 좋은 저장 가중치 복원
    def _load_best_model(self):
        self._load_from_checkpoint(self.state.best_model_checkpoint)


# 정답과 예측값의 차이를 여러 기준으로 계산
def compute_regression_metrics(prediction):
    ## -- 묶음 출력과 정답의 모양 통일 -- ##
    labels = np.asarray(prediction.label_ids).reshape(-1)
    predicted = np.asarray(prediction.predictions).reshape(-1)

    ## -- 제곱 오차와 평균 오차 계산 -- ##
    mse = float(mean_squared_error(labels, predicted))

    return {
        "mse": mse,
        "rmse": mse ** 0.5,
        "mae": float(mean_absolute_error(labels, predicted)),

        # 정답이 하나뿐이면 설명력 계산 생략
        "r2": float(r2_score(labels, predicted)) if len(labels) > 1 else 0.0,
    }


# 장치·입력 묶음·저장 조건을 학습 도구의 설정으로 변환
def build_training_args(config, training=True):
    ## -- 실행 장치와 사용 가능 여부 확인 -- ##
    device = config.get("device", "cuda")

    if device not in {"cpu", "cuda"}:
        raise ValueError("device must be cpu or cuda; select GPUs with CUDA_VISIBLE_DEVICES")

    # 요청한 장치를 사용할 수 없으면 다른 장치로 자동 전환하지 않기
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is requested but unavailable in this Python environment")

    ## -- 계산에 사용할 숫자 정밀도 확인 -- ##
    precision = config.get("precision", "fp32")

    if precision not in {"fp32", "fp16", "bf16"}:
        raise ValueError("precision must be fp32, fp16 or bf16")

    ## -- 학습과 예측에서 함께 사용하는 실행 조건 -- ##
    options = dict(
        # 실행 위치와 관계없이 기본 결과를 프로젝트 안에 저장
        output_dir=config.get(
            "output_dir", str(Path(__file__).resolve().parents[1] / "results/trainer"),
        ),

        ## -- 장치와 계산 정밀도 -- ##
        use_cpu=device == "cpu", fp16=precision == "fp16",
        bf16=precision == "bf16",

        ## -- 장치별 입력 수와 갱신 간격 -- ##
        per_device_train_batch_size=config.get("batch_size", 16),
        per_device_eval_batch_size=config.get("eval_batch_size", config.get("batch_size", 16)),
        gradient_accumulation_steps=config.get("gradient_accumulation_steps", 1),
        dataloader_num_workers=config.get("num_workers", 0),

        ## -- 실행 재현과 기록 방법 -- ##
        seed=config.get("num_seed", 510), report_to=config.get("report_to", []),

        # 단백질 입력과 추가 수치 열을 자동 삭제하지 않기
        remove_unused_columns=False,
    )

    ## -- 학습할 때만 필요한 갱신·평가·저장 조건 -- ##
    if training:
        options.update(
            ## -- 반복 횟수와 가중치 갱신 방법 -- ##
            # 지정한 경우 반복 횟수보다 먼저 적용
            num_train_epochs=config.get("max_epoch", 20), max_steps=config.get("max_steps", -1),
            learning_rate=config.get("lr", 5e-5), optim="adamw_torch",
            lr_scheduler_type=config.get("lr_scheduler_type", "constant"),  # 기본은 갱신 크기 유지

            ## -- 전체 학습 데이터를 한 번 처리한 뒤 평가·저장 -- ##
            eval_strategy="epoch", save_strategy="epoch",
            load_best_model_at_end=True,  # 마지막 저장본 대신 검증 결과가 가장 좋은 모델 복원

            ## -- Lightning과 같은 검증 평균제곱오차 기준 -- ##
            metric_for_best_model="mse", greater_is_better=False, max_grad_norm=0.0,
            save_total_limit=2,  # 학습 중 저장본의 보관 수 제한
        )

    return TrainingArguments(**options)


# 학습·검증 입력을 연결하고 필요 시 저장 시점부터 재개
def run_training(model, train_dataset, eval_dataset, collator, config, resume_from_checkpoint=None):
    ## -- 무작위 처리의 시작 조건 고정 -- ##
    set_seed(config.get("num_seed", 510))

    # Lightning과 같은 AdamW 기본값을 모든 학습 대상에 적용
    args = build_training_args(config)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=args.learning_rate,
    )

    ## -- 모델·입력 묶음·평가 기준 연결 -- ##
    trainer = ClearanceTrainer(
        model=model, args=args, optimizers=(optimizer, None),

        ## -- 학습과 검증에 서로 다른 입력 사용 -- ##
        train_dataset=train_dataset, eval_dataset=eval_dataset,
        data_collator=collator,

        ## -- 각 검증 시점의 예측 오차 기록 -- ##
        compute_metrics=compute_regression_metrics,
    )

    ## -- 신규 학습 또는 저장 시점부터 학습 실행 -- ##
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)

    return trainer


# 학습 설정을 읽어 데이터 준비부터 평가·저장까지 실행
def train_clearance(config_path, resume_from_checkpoint=None):
    # 학습 실행 시 공통 예측 기능을 연결하여 서로의 초기화를 기다리는 상황 방지
    from clearance_ft.modules.prediction import (
        affinity_path, load_biomarker, make_features, resolve_affinities,
        predict_BindingAffinity, resolve_path,
        restore_log_clearance, transform_features,
    )

    ## -- 실행 설정과 무작위 처리의 시작 조건 준비 -- ##
    cfg_file = Path(config_path)
    if not cfg_file.is_file():
        cfg_file = resolve_path(config_path)
    config = json.loads(cfg_file.read_text())
    set_seed(config.get("num_seed", 510))

    ## -- 이후 생성할 결과를 모을 저장 위치 확정 -- ##
    output_dir = resolve_path(config.get("output_dir", "results/clearance_trainer"))
    output_dir.mkdir(parents=True, exist_ok=True)
    config["output_dir"] = str(output_dir)

    ## -- 학습 원본 경로를 설정에서 조합 -- ##
    data_path = (
        resolve_path(config["data_folder"])
        / config["train_dataType"]
        / config["train_file"]
    )

    ## -- 정답의 로그 변환과 사용할 물성 열 선택 -- ##
    frame, _, _ = norm_dataset(
        pd.read_csv(data_path), config.get("feature_type", "default"),

        # 평가 데이터를 보기 전에 변환 기준 계산과 행 복제 보류
        scale=False, augmentation=False,
    )

    ## -- 같은 분자가 학습과 평가에 겹치지 않도록 분리 -- ##
    train_smiles, test_smiles = train_test_split(
        # 전체 분자 중 최종 평가용으로 남길 비율
        frame["SMILES"].drop_duplicates().to_numpy(), test_size=config.get("test_rate", 0.2),
        random_state=config.get("num_seed", 510),  # 실행을 반복해도 같은 분자로 분리
    )

    ## -- 학습 후보 안에서 모델 선택용 검증 분자 추가 분리 -- ##
    train_smiles, valid_smiles = train_test_split(
        # 학습 후보 안에서 검증용으로 남길 비율
        train_smiles, test_size=config.get("validation_rate", 0.2),
        random_state=config.get("num_seed", 510),  # 실행을 반복해도 같은 분자로 분리
    )

    ## -- 원본 표에서 각 묶음에 속하는 행 위치 기록 -- ##
    indices = {
        name: np.flatnonzero(frame["SMILES"].isin(values).to_numpy())
        for name, values in [
            ("train", train_smiles),
            ("validation", valid_smiles),
            ("test", test_smiles),
        ]
    }

    ## -- 분자 구조를 모델 입력으로 바꾸는 도구 준비 -- ##
    chem_tokenizer = build_tokenizer(config["chem_model"])

    proteins = load_protdata(
        resolve_path(config["prot_file"]), config.get("extend_protType", True),
    )

    def calculate(missing):
        return predict_BindingAffinity(
            load_biomarker(config), chem_tokenizer, build_tokenizer(config["prot_model"]),
            missing, proteins, None, config,
        )

    affinity = resolve_affinities(frame, proteins, affinity_path(config, proteins), calculate)
    affinity.to_csv(output_dir / "affinity.csv", index=False)
    features = make_features(frame, affinity)
    preprocessing = dict(
        # 이후 예측에서 검사할 입력 열 순서 / 추가 수치의 범위를 맞출지 여부
        feature_columns=list(features.columns), scale=config.get("scale", False),

        ## -- 정답 변환 방식과 입력 물성 종류 기록 -- ##
        # 최종 결과를 원래 크기로 돌리기 위한 정답 변환 기록 / 사용할 추가 물성 묶음 구분
        label_transform="log1p", feature_type=config.get("feature_type", "default"),
    )

    # Lightning에서는 결합값을 붙이기 전에 청소율과 물성만 변환
    labels = frame["Clint"].to_numpy()
    if preprocessing["scale"]:
        scaler = MinMaxScaler().fit(frame.iloc[indices["train"], 1:])
        preprocessing.update(
            scale_values=[1.0] * len(proteins) + scaler.scale_[1:].tolist(),
            offset=[0.0] * len(proteins) + scaler.min_[1:].tolist(),
            label_scale=float(scaler.scale_[0]), label_offset=float(scaler.min_[0]),
        )
        labels = labels * scaler.scale_[0] + scaler.min_[0]

    ## -- 모든 묶음에 같은 학습 기준 적용 -- ##
    values = transform_features(features, preprocessing)

    ## -- 값이 큰 데이터의 추가 복제는 학습 묶음에만 적용 -- ##
    if config.get("augmentation", False):
        train_indices = indices["train"]

        # 로그 변환된 정답이 4.5 이상인 학습 행을 한 번 더 사용
        indices["train"] = np.concatenate((
            train_indices,
            train_indices[frame.iloc[train_indices]["Clint"].to_numpy() >= 4.5],
        ))

    ## -- 분리한 행과 같은 순서로 분자·정답·추가 수치 연결 -- ##
    datasets = {
        name: ClearanceDataset(
            # 분리한 행의 순서로 분자 입력 구성
            chem_tokenizer, frame.iloc[index]["SMILES"],
            # 같은 행의 변환된 정답값 연결
            config["chem_max"], labels=labels[index],
            features=values[index],  # 같은 행의 변환된 추가 수치 연결
        )
        for name, index in indices.items()
    }

    ## -- 이전 설정의 목록 형태도 단일 계산 방식으로 해석 -- ##
    act_func = config.get("act_func", "relu")

    if isinstance(act_func, list):
        act_func = act_func[0]

    ## -- 입력 크기와 선택한 예측 방식에 맞는 모델 설정 준비 -- ##
    settings = dict(
        # 청소율을 계산할 예측 방식 선택 / 저장할 모델 설정의 가중치 갱신 크기
        model_type=config.get("model_type", "mlp"), lr=config.get("lr", 5e-5),
        dropout=config.get("dropout", 0.1),  # 일부 중간값을 제외하여 과도한 학습 완화

        ## -- 분자 모델과 추가 수치의 실제 크기 -- ##
        # 설정의 추정값 대신 실제 입력 열 수 사용
        model_name=config["chem_model"], feature_length=values.shape[1],
        act_func=act_func,  # 계산 층 사이에서 적용할 중간값 변환 방법
    )

    # 별도로 지정한 내부 모델 구성이 있으면 기본값에 적용
    settings.update(config.get("model_settings", {}))
    model = build_clearance_model(settings)

    ## -- 학습·검증 데이터를 연결하여 신규 학습 또는 학습 재개 -- ##
    trainer = run_training(
        # 가중치 갱신에 사용할 데이터
        model, datasets["train"],
        # 가중치 갱신 없이 모델 선택에 사용할 데이터 / 묶음을 만들 때만 입력 길이 맞춤
        datasets["validation"], ClearanceCollator(chem_tokenizer),
        # 지정된 경우 이전 학습 상태를 이어서 사용
        config, resume_from_checkpoint,
    )

    ## -- 선택된 모델의 검증 결과와 별도 평가 데이터 예측 -- ##
    validation = trainer.evaluate()
    prediction = trainer.predict(datasets["test"])

    ## -- 로그 변환을 되돌려 원래 크기의 정답·예측값 구성 -- ##
    result = frame.iloc[indices["test"]][["SMILES"]].reset_index(drop=True)
    result["Clint"] = np.expm1(frame.iloc[indices["test"]]["Clint"].to_numpy())
    result["predict"] = np.expm1(restore_log_clearance(prediction.predictions.reshape(-1), preprocessing))

    # 계산할 수 없는 값이나 무한대가 있으면 최종 저장 중단
    if not np.isfinite(result[["Clint", "predict"]].to_numpy()).all():
        raise ValueError("Non-finite clearance predictions; check the model before export")

    ## -- 여러 실행 과정에서 같은 결과를 중복 저장하지 않도록 제한 -- ##
    if trainer.is_world_process_zero():
        ## -- 최종 가중치와 예측에 필요한 변환 기준 저장 -- ##
        save_pt_model(trainer.model, output_dir, name="main")
        (output_dir / "preprocessing.json").write_text(json.dumps(preprocessing, indent=2))

        ## -- 사용한 설정과 검증·평가 지표 저장 -- ##
        (output_dir / "config_snapshot.json").write_text(json.dumps(config, indent=2))
        (output_dir / "metrics.json").write_text(json.dumps(
            {
                "validation_model_scale": validation,
                "test_model_scale": prediction.metrics,
            },
            indent=2,
        ))

        ## -- 실행 재현에 필요한 패키지·장치 정보 저장 -- ##
        (output_dir / "environment.json").write_text(json.dumps(
            {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "transformers": version("transformers"),
                "accelerate": version("accelerate"),
                "cuda_runtime": torch.version.cuda,  # 드라이버 표시와 별개인 내장 실행 환경 버전
                "device": str(trainer.args.device),  # 실제 계산에 사용한 장치 기록
            },
            indent=2,
        ))

        ## -- 원래 크기의 예측 결과와 데이터 분리 내역 저장 -- ##
        result.to_csv(output_dir / "predictions.csv", index=False)

        # 추가 복제된 학습 행도 실제 사용한 순서대로 기록
        for name, index in indices.items():
            frame.iloc[index][["SMILES"]].to_csv(output_dir / f"{name}_split.csv", index=False)

    return trainer, result
