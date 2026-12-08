## -- 기존 설정 접근 방식과 학습 결과 저장 보조 기능 -- ##

import os, json
import pandas as pd

from itertools import product


## -- 사전의 설정값을 속성 이름으로도 읽을 수 있도록 지원 -- ##
class DictX(dict):
    # 없는 설정값은 일반 속성 접근과 같은 오류로 전달
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as k:
            raise AttributeError(k)

    # 속성 이름으로 받은 값을 같은 이름의 설정에 기록
    def __setattr__(self, key, value):
        self[key] = value

    # 속성 삭제 요청을 설정 항목 삭제로 연결
    def __delattr__(self, key):
        try:
            del self[key]
        except KeyError as k:
            raise AttributeError(k)

    # 일반 사전과 구별할 수 있는 설정 표시 형태 제공
    def __repr__(self):
        return '<DictX ' + dict.__repr__(self) + '>'


# 저장된 설정 파일을 사전으로 읽기
def load_hparams(file_path):
    ## -- 파일을 읽은 뒤 자동으로 닫히도록 범위 제한 -- ##
    with open(file_path, 'r') as f:
        hparams = json.load(f)

    return hparams


# 설정값 후보들의 가능한 조합을 각각의 설정으로 구성
def generate_combinations(dic):
    ## -- 단일 값도 후보 하나를 가진 목록으로 취급 -- ##
    keys = dic.keys()
    values = (dic[key] if isinstance(dic[key], list) else [dic[key]] for key in keys)

    ## -- 설정 이름을 유지하며 모든 값 조합 생성 -- ##
    combinations = [dict(zip(keys, combination)) for combination in product(*values)]

    return combinations


# 이전 학습 흐름의 데이터·그림·평가 설정 저장
def save_result(
    config, result_dir,
    df_result: pd.DataFrame, output_devlog: dict,
    output_testlog: dict, df_train: pd.DataFrame=None,
    df_test: pd.DataFrame=None, df_duplData: pd.DataFrame=None,
):
    ## -- 모델·학습 조건·평가 결과로 저장 폴더 구분 -- ##
    result_name = (
        f"{config.model_type}_{config.train_dataType}"  # 예측 방식과 데이터 종류 구분
        f"_seed{config.num_seed}_r2_{output_testlog['r2']:.3f}"  # 반복 실행 조건과 평가값 구분
    )
    result_path = f"results/{result_dir}/{config.feature_type}_{result_name}"

    if not os.path.exists(result_path):
        os.makedirs(result_path)

    ## -- 제공된 학습·평가 데이터만 별도 저장 -- ##
    if df_train is not None:
        df_train.to_csv(f'{result_path}/train.csv', index=False)

    if df_test is not None:
        df_test.to_csv(f'{result_path}/test.csv', index=False)

    ## -- 예측 결과 표 저장 -- ##
    result_file = f'{result_path}/results.csv'
    df_result.to_csv(result_file, index=False)
    print('-----------------Save prediction result ----------------------')

    ## -- 그림 저장 기능은 실제 사용할 때만 불러오기 -- ##
    save_file = os.path.join(result_path, "figure.png")
    from clearance_ft.utils.plot import draw_boundaryplot

    slop = draw_boundaryplot(df_result, save_file, df_duplData)

    ## -- 기존 결과 분석 코드에서 읽는 설정 이름 유지 -- ##
    submit_config = {
        ## -- 모델과 데이터 구분 -- ##
        "model_type": config.model_type,
        "chem_model": config.chem_model,
        "checkpoint_name": config.checkpoint_name,
        "feature_type": config.feature_type,
        "test_rate": config.test_rate,

        ## -- 데이터 가공과 입력 조건 -- ##
        "data_augmentation": config.augmentation,  # 학습 데이터의 추가 복제 여부
        "protainData_extended": config.extend_protType,  # 기존 분석 파일과의 호환을 위해 철자 유지
        "scale": config.scale,  # 입력값 범위를 맞추는 전처리 사용 여부
        "chem_max": config.chem_max,  # 분자 입력을 자를 최대 길이
        "batch_size": config.batch_size,  # 한 번에 계산한 입력 수

        ## -- 학습 조건 -- ##
        "lr": config.lr,  # 가중치를 갱신하는 크기
        "dropout": config.dropout,  # 학습 중 제외할 중간값의 비율
        "max_epoch": config.max_epoch,  # 학습 데이터 전체를 반복 처리할 횟수
        "test_sampling_type": config.sampling_type,  # 이전 평가 입력 구성 방식 기록

        ## -- 검증 데이터의 예측 오차와 일치 정도 -- ##
        "valid_MSE": str(output_devlog['rmse']),
        "valid_MAE": str(output_devlog['MAE']),
        "valid_r2": str(output_devlog['r2']),
        "valid_rm2": str(output_devlog['rm2']),
        "valid_CI": str(output_devlog['ci']),

        ## -- 평가 데이터의 예측 오차와 일치 정도 -- ##
        "test_MSE": str(output_testlog['rmse']),
        "test_MAE": str(output_testlog['MAE']),
        "test_r2": str(output_testlog['r2']),
        "test_rm2": str(output_testlog['rm2']),
        "test_CI": str(output_testlog['ci']),
        "slop": str(slop),  # 기존 그림 저장 함수가 돌려준 분석값 유지
    }

    ## -- 결과를 해석할 때 사용할 설정과 지표 파일 저장 -- ##
    with open(os.path.join(result_path, "config.json"), 'w', encoding='utf-8') as mf:
        json.dump(submit_config, mf, indent='\t')

    print('Done.')
