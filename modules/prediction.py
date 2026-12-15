"""DTI 결합값 조회와 청소율 예측."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import torch

from clearance_ft.modules.biomarker import BiomarkerModel
from clearance_ft.modules.clearance import build_clearance_model
from clearance_ft.modules.dataloader import (
    BiomarkerDataset, ClearanceCollator, ClearanceDataset, build_tokenizer,
)
from clearance_ft.modules.training import ClearanceTrainer, build_training_args
from clearance_ft.utils.preprocess import load_protdata
from clearance_ft.utils.utils import DictX

ROOT = Path(__file__).resolve().parents[1]


def resolve_path(path):
    return ROOT / path


# 모델 복원
def load_biomarker(config):
    path = resolve_path(config.get("biomarker_hparams", "checkpoint/biomarker_hparams.json"))
    settings = json.loads(path.read_text())
    for key in ("loss_fn", "layer_limit", "initialize_pretrained"):
        settings.pop(key, None)
    settings.update(d_pretrained=False, p_pretrained=False)

    model = BiomarkerModel(**settings)
    weights = resolve_path(config.get("biomarker_checkpoint", "checkpoint/biomarker.pt"))
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return model.requires_grad_(False).eval()


def load_clearance_models(config=None):
    if config is None:
        config = json.loads((ROOT / "config/0_predict.json").read_text())
    config = DictX(config)

    path = resolve_path(config.get("clearance_hparams", "checkpoint/main_hparams.json"))
    settings = json.loads(path.read_text())
    settings.pop("df_testColData", None)
    settings["initialize_pretrained"] = False
    clearance = build_clearance_model(settings)
    weights = resolve_path(config.get("clearance_checkpoint", "checkpoint/main.pt"))
    clearance.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))

    preprocessing = None
    if config.get("preprocessing_file"):
        preprocessing = json.loads(resolve_path(config.preprocessing_file).read_text())
    elif config.get("scale"):
        raise ValueError("Scaled inference requires the training preprocessing_file")

    return dict(
        config=config, preprocessing=preprocessing,
        chem_tokenizer=build_tokenizer(config.chem_model),
        prot_tokenizer=build_tokenizer(config.prot_model),
        df_protData=load_protdata(resolve_path(config.prot_file), config.extend_protType),
        biomarker_model=load_biomarker(config), clearance_model=clearance.eval(),
        affinity_path=affinity_path(config),
    )


# 학습·예측 공용 결합값 표
def affinity_path(config):
    if config.get("affinity_file"):
        return resolve_path(config["affinity_file"])

    folder = resolve_path(config.get("affinity_folder", "dataset/affinity_fin"))
    path = folder / "affinity.csv"
    if not path.exists():
        # 이전 버전의 표가 하나만 있으면 새 파일을 만들지 않고 계속 사용
        previous = list(folder.glob("affinity_*.csv"))
        if len(previous) == 1:
            return previous[0]
    return path


def resolve_affinities(frame, proteins, path, calculate):
    smiles = frame["SMILES"]
    columns = list(proteins["name"])
    cached = pd.DataFrame(columns=columns)
    if path.is_file():
        # UGT와 SULT의 1A1 열을 원래 이름과 위치로 유지
        header = pd.read_csv(path, header=None, nrows=1, dtype=str).iloc[0].tolist()
        if header != ["SMILES", *columns]:
            raise ValueError("Affinity columns must match the ordered protein panel")
        table = pd.read_csv(path, dtype={"SMILES": str}, keep_default_na=False)
        cached = table.set_index("SMILES")
        cached.columns = columns
        cached = cached.apply(pd.to_numeric, errors="coerce")
        invalid = ~np.isfinite(cached.to_numpy()).all(axis=1)
        cached = cached[~(invalid & cached.index.isin(smiles))]

    missing = smiles[~smiles.isin(cached.index)].drop_duplicates()
    if len(missing):
        fresh = calculate(missing.to_frame().reset_index(drop=True)).set_index("SMILES")
        if not np.isfinite(fresh.to_numpy()).all():
            raise ValueError("Non-finite DTI predictions")
        cached = pd.concat([cached, fresh]) if len(cached) else fresh
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as stream:
            cached.to_csv(stream)
        Path(stream.name).replace(path)

    return cached.reindex(smiles).reset_index()


@torch.inference_mode()
def predict_BindingAffinity(
    model, chem_tokenizer, prot_tokenizer, df_chem, df_prot, result_file, config,
):
    if df_chem.empty:
        return pd.DataFrame(columns=["SMILES", *df_prot["name"]])

    dataset = BiomarkerDataset(
        chem_tokenizer, prot_tokenizer, df_chem["SMILES"], df_prot["aas"],
        config["chem_max"], config["prot_max"],
    )
    trainer = ClearanceTrainer(
        model=model, args=build_training_args(config, training=False),
        data_collator=ClearanceCollator(chem_tokenizer, prot_tokenizer),
    )
    output = trainer.predict(dataset).predictions.reshape(len(df_chem), len(df_prot))
    affinities = pd.DataFrame(output, columns=list(df_prot["name"]))
    affinities.insert(0, "SMILES", df_chem["SMILES"].to_numpy())

    if result_file is not None:
        path = Path(result_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        affinities.to_csv(path, index=False)
    return affinities


# 결합값 뒤에 선택한 물성을 학습 순서대로 연결
def make_features(frame, affinities):
    values = affinities.iloc[:, 1:].reset_index(drop=True)
    descriptors = frame.drop(columns=["SMILES", "Clint"]).reset_index(drop=True)
    return pd.concat([values, descriptors], axis=1)


def transform_features(features, preprocessing):
    values = features.to_numpy(dtype=np.float32)
    if not preprocessing:
        return values
    if list(features.columns) != preprocessing["feature_columns"]:
        raise ValueError("Feature order differs from the training configuration")
    if preprocessing["scale"]:
        values = values * np.asarray(preprocessing["scale_values"]) + preprocessing["offset"]
    return values.astype(np.float32, copy=False)


def restore_log_clearance(values, preprocessing):
    if not preprocessing or "label_scale" not in preprocessing:
        return values
    return (values - preprocessing["label_offset"]) / preprocessing["label_scale"]


# 단일 SMILES 예측
def predict_clearance(
    SMILES, preloaded_models=None, config=None, output_dir=None, *, logp=None, fup=None,
):
    if not isinstance(SMILES, str) or not SMILES.strip():
        raise ValueError("A non-empty SMILES string is required")

    models = preloaded_models if preloaded_models is not None else load_clearance_models(config)
    config = models["config"]
    frame = pd.DataFrame({"SMILES": [SMILES], "Clint": [0.0]})
    feature_type = config.get("feature_type", "default").lower()
    if feature_type == "features":
        if logp is None or fup is None or not np.isfinite(logp) or not 0 <= fup <= 1:
            raise ValueError("Provide a finite logp and fup between 0 and 1")
        frame["logP"] = logp
        frame["Fup"] = fup
    elif feature_type != "default" or logp is not None or fup is not None:
        raise ValueError("Use default for SMILES alone or features for SMILES + LogP/Fup")

    proteins = models["df_protData"]
    tokenizer = models["chem_tokenizer"]

    def calculate(missing):
        return predict_BindingAffinity(
            models["biomarker_model"], tokenizer, models["prot_tokenizer"],
            missing, proteins, None, config,
        )

    path = models.get("affinity_path") or affinity_path(config)
    affinities = resolve_affinities(frame, proteins, path, calculate)
    if output_dir:
        folder = Path(output_dir) / "clearance_affinity"
        folder.mkdir(parents=True, exist_ok=True)
        affinities.to_csv(folder / "pred_result.csv", index=False)

    preprocessing = models.get("preprocessing")
    features = transform_features(make_features(frame, affinities), preprocessing)
    dataset = ClearanceDataset(tokenizer, frame["SMILES"], config["chem_max"], features=features)
    trainer = ClearanceTrainer(
        model=models["clearance_model"], args=build_training_args(config, training=False),
        data_collator=ClearanceCollator(tokenizer),
    )
    predictions = trainer.predict(dataset).predictions.reshape(-1)
    predictions = restore_log_clearance(predictions, preprocessing)
    return pd.DataFrame({"SMILES": frame["SMILES"], "predict": predictions}), predictions


def run_clearance(input_smiles, preloaded_models, output_dir=None, *, logp=None, fup=None):
    frame, predictions = predict_clearance(
        input_smiles, preloaded_models, output_dir=output_dir, logp=logp, fup=fup,
    )
    frame["predict"] = np.expm1(predictions)
    frame["Clint"] = frame["predict"]
    return frame
