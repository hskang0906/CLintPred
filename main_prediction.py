## -- 명령 입력으로 청소율 예측 및 기존 외부 호출 경로 유지 -- ##

from argparse import ArgumentParser
import json
from pathlib import Path

from clearance_ft.modules.prediction import (
    load_clearance_models,
    predict_BindingAffinity,
    predict_clearance,
    run_clearance,
)

# 상위 프로그램에서 사용하는 공개 함수 목록 유지
__all__ = ["load_clearance_models", "predict_clearance", "run_clearance"]


# 입력 분자를 예측하고 화면과 파일로 결과 제공
def main():
    ## -- 입력 분자·모델 설정·결과 위치 지정 -- ##
    parser = ArgumentParser(description="Predict clearance with Hugging Face Trainer")
    parser.add_argument("--smiles", required=True)
    parser.add_argument("--config", default=str(Path(__file__).parent / "config/0_predict.json"))
    parser.add_argument("--output_dir", default="./results")
    parser.add_argument("--logp", type=float)
    parser.add_argument("--fup", type=float)

    args = parser.parse_args()

    ## -- 설정에 맞는 가중치를 읽고 단일 분자 예측 -- ##
    models = load_clearance_models(json.loads(Path(args.config).read_text()))
    result = run_clearance(args.smiles, models, args.output_dir, logp=args.logp, fup=args.fup)

    ## -- 결과 폴더 준비 후 최종 예측값 저장 -- ##
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_dir / "predict.csv", index=False)

    print(result.to_string(index=False))


## -- 파일 직접 실행 시 명령 입력 처리 -- ##
if __name__ == "__main__":
    main()
