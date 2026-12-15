## -- 모델 복원과 결합값·청소율의 두 단계 예측 -- ##

import hashlib
import json
from tempfile import NamedTemporaryFile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from clearance_ft.modules.biomarker import BiomarkerModel
from clearance_ft.modules.training import ClearanceTrainer, build_training_args
from clearance_ft.modules.clearance import build_clearance_model
from clearance_ft.modules.dataloader import (
    build_tokenizer,
    BiomarkerDataset,
    ClearanceCollator,
    ClearanceDataset,
)
from clearance_ft.utils.preprocess import load_protdata
from clearance_ft.utils.utils import DictX

# 설정에 기록된 상대 경로의 기준 위치
ROOT = Path(__file__).resolve().parents[1]


# 상대 경로를 프로젝트 기준의 실제 파일 위치로 변환
def resolve_path(path):
    path = Path(path)

    return path if path.is_absolute() else ROOT / path


# 약물·단백질 결합 예측 모델의 구성과 가중치 복원
def load_biomarker(config):
    ## -- 지정한 모델 구성 파일 읽기 -- ##
    path = resolve_path(config.get("biomarker_hparams", "checkpoint/biomarker_hparams.json"))
    settings = json.loads(path.read_text())

    ## -- 기존 모델 생성에도 전달하지 않았던 이전 설정 제외 -- ##
    settings.pop("loss_fn", None)
    settings.pop("layer_limit", None)

    ## -- 저장 가중치를 사용할 때 원본 가중치 중복 읽기 방지 -- ##
    initialize = settings.pop("initialize_pretrained", False)
    settings["d_pretrained"] = initialize and settings.get("d_pretrained", True)
    settings["p_pretrained"] = initialize and settings.get("p_pretrained", True)

    ## -- 모델 구성에 맞는 계산 층 생성 -- ##
    model = BiomarkerModel(**settings)
    weights = resolve_path(config.get("biomarker_checkpoint", "checkpoint/biomarker.pt"))

    # 가중치 항목이 모델과 정확히 일치하는 경우에만 복원
    model.load_state_dict(
        # 누락되거나 남는 가중치 항목을 허용하지 않기
        torch.load(weights, map_location="cpu", weights_only=True), strict=True,
    )

    # 청소율 학습과 분리된 추론 전용 DTI 가중치
    return model.requires_grad_(False).eval()


# 두 예측 모델·입력 변환 도구·전처리 기준을 한 번에 준비
def load_clearance_models(config=None):
    ## -- 별도 설정이 없으면 프로젝트의 기본 예측 설정 사용 -- ##
    if config is None:
        config = json.loads((ROOT / "config/0_predict.json").read_text())

    # 기존 외부 호출과 같은 설정 접근 방식 유지
    config = DictX(config)

    ## -- 분자·단백질 입력 변환 도구와 단백질 기준 데이터 준비 -- ##
    chem_tokenizer = build_tokenizer(config.chem_model)
    prot_tokenizer = build_tokenizer(config.prot_model)
    proteins = load_protdata(resolve_path(config.prot_file), config.extend_protType)

    ## -- 첫 단계인 약물·단백질 결합 예측 모델 복원 -- ##
    biomarker = load_biomarker(config)

    ## -- 두 번째 단계인 청소율 예측 모델의 구성 읽기 -- ##
    settings = json.loads(
        resolve_path(config.get("clearance_hparams", "checkpoint/main_hparams.json")).read_text()
    )

    # 기존 구성 파일에만 남아 있는 미사용 항목 제외
    settings.pop("df_testColData", None)

    # 저장 가중치 복원에 앞서 원본 가중치를 읽지 않도록 지정
    settings["initialize_pretrained"] = False
    clearance = build_clearance_model(settings)

    ## -- 청소율 모델의 가중치 항목을 엄격히 검사하여 복원 -- ##
    weights = resolve_path(config.get("clearance_checkpoint", "checkpoint/main.pt"))
    clearance.load_state_dict(
        # 누락되거나 남는 가중치 항목을 허용하지 않기
        torch.load(weights, map_location="cpu", weights_only=True), strict=True,
    )

    ## -- 두 모델의 분자 입력 기준과 예측 설정 일치 확인 -- ##
    if (
        settings["model_name"] != config.chem_model
        or biomarker.model_settings["drug_model_name"] != config.chem_model
    ):
        raise ValueError("Chemical model identifiers must match the inference configuration")

    # 단백질 입력 변환 기준도 결합 예측 모델과 일치해야 진행
    if biomarker.model_settings["prot_model_name"] != config.prot_model:
        raise ValueError("Protein model identifier must match the inference configuration")

    ## -- 학습에서 사용한 입력 열 순서와 값 변환 기준 읽기 -- ##
    preprocessing = None

    if config.get("preprocessing_file"):
        preprocessing = json.loads(resolve_path(config.preprocessing_file).read_text())

    # 값의 범위를 맞추는 설정에는 학습 때 저장한 변환 기준 필요
    if config.get("scale") and preprocessing is None:
        raise ValueError("Scaled inference requires the training preprocessing_file")

    feature_type = config.get("feature_type", "default").lower()
    if feature_type in {"default", "features"}:
        columns = list(proteins["name"])
        if feature_type == "features":
            columns.extend(["logP", "Fup"])
        if settings["feature_length"] != len(columns) or (
            preprocessing and preprocessing["feature_columns"] != columns
        ):
            raise ValueError("Protein panel and descriptors must match the trained model")

    ## -- 반복 호출에서 함께 재사용할 예측 구성 반환 -- ##
    return dict(
        ## -- 입력 변환 도구와 단백질 기준 -- ##
        # 반복 예측에서 같은 분자 변환 기준 재사용 / 반복 예측에서 같은 단백질 변환 기준 재사용
        chem_tokenizer=chem_tokenizer, prot_tokenizer=prot_tokenizer,
        df_protData=proteins,  # 청소율 입력을 구성할 단백질 순서 유지

        ## -- 복원한 두 예측 모델 -- ##
        # 첫 단계의 결합값 계산에 사용 / 평가 모드로 청소율 계산 준비
        biomarker_model=biomarker, clearance_model=clearance.eval(),

        ## -- 실행 설정과 학습에서 저장한 변환 기준 -- ##
        # 상위 프로그램의 반복 호출에 같은 실행 조건 제공 / 새로 계산하지 않고 학습 때의 변환 기준 재사용
        config=config, preprocessing=preprocessing,
        affinity_path=affinity_path(config, proteins),
    )


# DTI 가중치와 효소 서열·순서가 달라지면 별도 표 사용
def affinity_path(config, proteins):
    if config.get("affinity_file"):
        return resolve_path(config["affinity_file"])

    weights = resolve_path(config.get("biomarker_checkpoint", "checkpoint/biomarker.pt"))
    settings = resolve_path(config.get("biomarker_hparams", "checkpoint/biomarker_hparams.json"))
    with weights.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256")
    digest.update(settings.read_bytes())
    digest.update(proteins[["name", "aas"]].to_csv(index=False).encode())
    digest.update(json.dumps([config["chem_max"], config["prot_max"]]).encode())
    folder = resolve_path(config.get("affinity_folder", "dataset/affinity_fin"))
    return folder / f"affinity_{digest.hexdigest()[:20]}.csv"


# 동일한 SMILES의 완전한 행만 재사용하고 누락된 분자는 한 번씩 계산
def resolve_affinities(frame, proteins, path, calculate):
    columns = ["SMILES", *proteins["name"]]
    smiles = frame["SMILES"]
    cached = pd.DataFrame(columns=columns)
    if path.is_file():
        # UGT와 SULT의 1A1 두 열을 원래 위치 그대로 유지
        header = pd.read_csv(path, header=None, nrows=1, dtype=str, keep_default_na=False)
        if header.iloc[0].tolist() != columns:
            raise ValueError("Affinity columns must match the ordered protein panel")
        cached = pd.read_csv(path, dtype={"SMILES": str}, keep_default_na=False)
        cached.columns = columns
        if cached["SMILES"].duplicated().any():
            raise ValueError("Duplicate SMILES in affinity table")
        values = cached.iloc[:, 1:].apply(pd.to_numeric, errors="coerce")
        cached = pd.concat([cached[["SMILES"]], values], axis=1)
        invalid = ~np.isfinite(values.to_numpy()).all(axis=1)
        cached = cached[~(invalid & cached["SMILES"].isin(smiles))]

    missing = smiles[~smiles.isin(cached["SMILES"])].drop_duplicates().reset_index(drop=True)
    if len(missing):
        fresh = calculate(missing.to_frame())
        if (
            list(fresh.columns) != columns
            or not np.array_equal(fresh["SMILES"], missing)
            or not np.isfinite(fresh.iloc[:, 1:].to_numpy()).all()
        ):
            raise ValueError("Invalid DTI predictions")
        cached = pd.concat([cached, fresh], ignore_index=True) if len(cached) else fresh
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False, mode="w") as stream:
            cached.to_csv(stream, index=False)
        Path(stream.name).replace(path)

    return cached.set_index("SMILES").reindex(smiles).reset_index()


# 각 분자와 모든 기준 단백질 사이의 결합값 계산
@torch.inference_mode()
def predict_BindingAffinity(
    model, chem_tokenizer,
    prot_tokenizer, df_chem,
    df_prot, result_file,
    config,
):
    ## -- 분자 입력이 없으면 같은 열 구조의 빈 결과 반환 -- ##
    if not len(df_chem):
        return pd.DataFrame(columns=["SMILES", *df_prot["name"]])

    ## -- 분자 우선·단백질 순서로 계산할 입력 쌍 준비 -- ##
    dataset = BiomarkerDataset(
        chem_tokenizer, prot_tokenizer,
        df_chem["SMILES"], df_prot["aas"],
        # 분자 입력을 자를 최대 길이 / 단백질 입력을 자를 최대 길이
        config["chem_max"], config["prot_max"],
    )

    ## -- 학습 없이 묶음별 결합값을 계산할 실행 도구 구성 -- ##
    trainer = ClearanceTrainer(
        # 가중치 갱신 조건을 제외한 실행 설정
        model=model, args=build_training_args(config, training=False),
        data_collator=ClearanceCollator(chem_tokenizer, prot_tokenizer),
    )

    ## -- 조합별 출력을 분자별 한 행의 단백질 결합값으로 정리 -- ##
    output = trainer.predict(dataset).predictions.reshape(len(df_chem), len(df_prot))
    affinities = pd.DataFrame(output, columns=list(df_prot["name"]))
    # 원본 분자 순서를 결과 첫 열에 보존
    affinities.insert(0, "SMILES", df_chem["SMILES"].to_numpy())

    ## -- 요청한 경우에만 중간 결합값 파일 저장 -- ##
    if result_file is not None:
        path = Path(result_file)
        path.parent.mkdir(parents=True, exist_ok=True)

        affinities.to_csv(path, index=False)

    return affinities


# 같은 분자의 결합값과 추가 물성을 하나의 입력 표로 연결
def make_features(frame, affinities):
    ## -- 반복된 분자가 있어도 두 표의 행 순서 일치 확인 -- ##
    if not np.array_equal(frame["SMILES"].to_numpy(), affinities["SMILES"].to_numpy()):
        raise ValueError("Affinity and compound rows must be aligned")

    ## -- 분자 이름과 정답을 제외한 수치 입력만 연결 -- ##
    return pd.concat(
        (
            affinities.iloc[:, 1:].reset_index(drop=True),
            frame.drop(columns=["SMILES", "Clint"]).reset_index(drop=True),
        ),
        axis=1,  # 각 분자의 결합값 뒤에 물성 열을 연결
    )


# 학습에서 정한 열 순서와 값의 범위를 예측 입력에도 적용
def transform_features(features, preprocessing):
    ## -- 별도 전처리 기준이 없으면 원래 수치 그대로 사용 -- ##
    if preprocessing is None:
        return features.to_numpy(dtype=np.float32)

    ## -- 값이 같아도 입력 열의 순서가 다르면 예측 중단 -- ##
    if list(features.columns) != preprocessing["feature_columns"]:
        raise ValueError("Feature order differs from the training configuration")

    values = features.to_numpy(dtype=np.float32)

    ## -- 학습 데이터에서 계산한 비율과 이동량만 재사용 -- ##
    if preprocessing["scale"]:
        values = (
            values * np.asarray(preprocessing["scale_values"])
            + np.asarray(preprocessing["offset"])
        )

    return values.astype(np.float32)  # 입력값의 계산 정밀도를 실수형으로 통일


# 이전 Trainer 가중치는 로그 청소율을 직접 예측
def restore_log_clearance(values, preprocessing):
    if not preprocessing or "label_scale" not in preprocessing:
        return values
    return (values - preprocessing["label_offset"]) / preprocessing["label_scale"]


# 단일 분자의 결합값을 먼저 계산한 뒤 청소율 예측
def predict_clearance(
    SMILES, preloaded_models=None, config=None, output_dir=None, *, logp=None, fup=None,
):
    ## -- 비어 있지 않은 분자 구조 문자열인지 확인 -- ##
    if not isinstance(SMILES, str) or not SMILES.strip():
        raise ValueError("A non-empty SMILES string is required")

    ## -- 미리 준비한 모델이 있으면 다시 읽지 않고 재사용 -- ##
    models = load_clearance_models(config) if preloaded_models is None else preloaded_models
    config = models["config"]
    frame = pd.DataFrame({"SMILES": [SMILES], "Clint": [0.0]})
    feature_type = config.get("feature_type", "default").lower()
    if feature_type == "features":
        if logp is None or fup is None or not np.isfinite([logp, fup]).all():
            raise ValueError("The DTI + LogP/Fup model requires finite logp and fup")
        if not 0 <= fup <= 1:
            raise ValueError("fup must be a fraction between 0 and 1")
        frame["logP"] = logp
        frame["Fup"] = fup
    elif feature_type != "default" or logp is not None or fup is not None:
        raise ValueError("Use default for SMILES alone or features for SMILES + LogP/Fup")

    ## -- 결과 위치를 지정한 경우 분자별 중간 파일 경로 준비 -- ##
    result_file = None

    if output_dir:
        digest = hashlib.sha256(SMILES.encode()).hexdigest()[:16]
        result_file = Path(output_dir) / "clearance_affinity" / f"pred_result_{digest}.csv"

    ## -- 첫 단계: 기준 단백질별 결합값 계산 -- ##
    proteins = models["df_protData"]
    path = models.get("affinity_path") or affinity_path(config, proteins)

    def calculate(missing):
        return predict_BindingAffinity(
            models["biomarker_model"], models["chem_tokenizer"], models["prot_tokenizer"],
            missing, proteins, None, config,
        )

    affinities = resolve_affinities(frame, proteins, path, calculate)
    if result_file is not None:
        result_file.parent.mkdir(parents=True, exist_ok=True)
        affinities.to_csv(result_file, index=False)

    ## -- 학습 때와 같은 열 순서와 범위로 청소율 입력 구성 -- ##
    features = transform_features(make_features(frame, affinities), models.get("preprocessing"))
    dataset = ClearanceDataset(
        models["chem_tokenizer"], frame["SMILES"],
        # 분자 입력을 자를 최대 길이 / 학습과 같은 순서로 정리한 추가 수치 전달
        config["chem_max"], features=features,
    )

    ## -- 두 번째 단계: 분자 구조와 결합값으로 청소율 계산 -- ##
    trainer = ClearanceTrainer(
        # 가중치 갱신 조건을 제외한 실행 설정
        model=models["clearance_model"], args=build_training_args(config, training=False),
        # 청소율 입력에는 단백질 서열이 아닌 계산된 결합값 사용
        data_collator=ClearanceCollator(models["chem_tokenizer"]),
    )

    predictions = trainer.predict(dataset).predictions.reshape(-1)
    predictions = restore_log_clearance(predictions, models.get("preprocessing"))

    return pd.DataFrame({"SMILES": frame["SMILES"], "predict": predictions}), predictions


# 예측값을 원래 청소율 크기로 복원하여 외부 프로그램에 반환
def run_clearance(input_smiles, preloaded_models, output_dir=None, *, logp=None, fup=None):
    ## -- 로그 크기의 예측값과 분자별 결과 표 생성 -- ##
    frame, predictions = predict_clearance(
        input_smiles, preloaded_models, output_dir=output_dir, logp=logp, fup=fup,
    )

    ## -- 학습에서 적용한 로그 변환을 되돌려 반환 열 구성 -- ##
    frame["predict"] = np.expm1(predictions)
    frame["Clint"] = frame["predict"]

    return frame
