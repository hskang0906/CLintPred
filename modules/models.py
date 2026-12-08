## -- 공통 계산 층·중간값 변환·모델 출력 통합 관리 -- ##

import copy
from collections import OrderedDict

import torch
from torch import nn
from transformers.modeling_outputs import SequenceClassifierOutput


# 중간 계산값을 변환할 방법과 실제 계산 층 연결
ACT2CLS = {
    "relu": nn.ReLU,
    "relu6": nn.ReLU6,
    "gelu": nn.GELU,
    "elu": nn.ELU,
    "sigmoid": nn.Sigmoid,
    "tanh": nn.Tanh,
}


## -- 요청할 때마다 독립적인 계산 층 생성 -- ##
class ClassInstantier(OrderedDict):
    # 이름에 해당하는 계산 층을 새 객체로 반환
    def __getitem__(self, key):
        # 이름에 연결된 계산 방법과 별도 실행 조건 확인
        content = super().__getitem__(key)
        cls, kwargs = content if isinstance(content, tuple) else (content, {})

        # 요청할 때마다 새로운 계산 층을 반환
        return cls(**kwargs)


# 모델 사이에서 같은 계산 층 객체를 공유하지 않도록 생성 방식 보관
ACT2FN = ClassInstantier(ACT2CLS)


# 설정에 기록된 이름을 중간값 변환 계산으로 연결
def get_actfunction(activation_string):
    # 지원하는 계산 이름만 모델 구성에 사용
    if activation_string in ACT2FN:
        return ACT2FN[activation_string]
    else:
        raise KeyError(
            f"function {activation_string} not found "
            f"in ACT2FN mapping {list(ACT2FN.keys())}"
        )


# 원본 모델을 유지하면서 앞부분의 지정한 계산 층만 가진 복사본 생성
def deleteEncodingLayers(model, num_layers_to_keep):
    ## -- 원본 계산 층과 선택한 층을 담을 목록 준비 -- ##
    oldModuleList = model.encoder.layer
    newModuleList = nn.ModuleList()

    # 원래 순서를 유지하며 필요한 앞부분의 계산 층 선택
    for i in range(num_layers_to_keep):
        newModuleList.append(oldModuleList[i])

    # 원본 모델과 독립적인 복사본에 선택한 층 연결
    copyOfModel = copy.deepcopy(model)
    copyOfModel.encoder.layer = newModuleList

    return copyOfModel


# 입력 크기를 바꾸는 계산과 중간값 변환·일부 값 제외를 한 묶음으로 구성
def make_sequential(
    input_dim: int, output_dim: int,
    act_function: str = "relu", dropout: float = 0.1,
    shift: float = 0.0,
):
    # 설정 이름의 대소문자와 관계없이 같은 계산 방법 선택
    act_func = get_actfunction(act_function.lower())

    # 입력 크기 변경과 중간값 변환을 지정한 순서로 연결
    sequencial = nn.Sequential(nn.Linear(input_dim, output_dim), act_func, nn.Dropout(dropout))

    return sequencial


# 입력 내부의 관계를 종합하는 계산 층 구성
def make_encoder(
    input_dim: int, num_heads: int,
    num_layers: int, act_function: str = "relu",
    dropout: float = 0.1,
):
    # 설정 이름의 대소문자와 관계없이 같은 계산 방법 선택
    act_func = get_actfunction(act_function.lower())

    ## -- 입력 크기에 맞는 관계 계산 층 생성 -- ##
    seq_trans_encoder_layer = nn.TransformerEncoderLayer(
        d_model=input_dim, nhead=num_heads,
        dim_feedforward=input_dim * num_heads, dropout=dropout,
        activation=act_func,
    )
    # 같은 형태의 관계 계산을 지정한 횟수만큼 연결
    seqTransEncoder = nn.TransformerEncoder(seq_trans_encoder_layer, num_layers=num_layers)

    return seqTransEncoder


# 두 입력 사이의 관계를 계산하는 계산 층 구성
def make_decoder(
    input_dim: int, num_heads: int,
    num_layers: int, act_function: str = "relu",
    dropout: float = 0.1,
):
    # 설정 이름의 대소문자와 관계없이 같은 계산 방법 선택
    act_func = get_actfunction(act_function.lower())

    ## -- 두 입력 사이의 관계를 계산할 층 생성 -- ##
    seq_trans_decoder_layer = nn.TransformerDecoderLayer(
        d_model=input_dim, nhead=num_heads,
        dim_feedforward=input_dim * num_heads, dropout=dropout,
        activation=act_func,
    )
    # 같은 형태의 관계 계산을 지정한 횟수만큼 연결
    seqTransDecoder = nn.TransformerDecoder(seq_trans_decoder_layer, num_layers=num_layers)

    return seqTransDecoder


# 학습 도구에서 읽을 수 있도록 예측값과 오차를 묶어 반환
def regression_output(logits, labels=None):
    ## -- 정답이 없으면 예측값만 반환할 수 있도록 준비 -- ##
    loss = None

    # 정답의 자료형과 모양을 예측값에 맞춰 오차 계산
    if labels is not None:
        loss = nn.functional.smooth_l1_loss(logits, labels.to(logits).reshape_as(logits))

    # 여러 입력의 예측값을 세로 방향으로 묶어 반환
    return SequenceClassifierOutput(loss=loss, logits=logits.unsqueeze(-1))


## -- 입력 내부의 관계를 종합하는 계산 층 -- ##
class transformerEncoder(nn.Module):
    # 입력 크기와 반복 층수에 맞춘 관계 계산부 구성
    def __init__(self, input_dim, num_heads=2, num_layers=18, act_function="relu", dropout=0.1):
        super().__init__()

        ## -- 입력 크기와 관계 계산 방법 지정 -- ##
        layer = nn.TransformerEncoderLayer(
            d_model=input_dim, nhead=num_heads,
            dim_feedforward=input_dim * num_heads,  # 중간 계산 크기를 입력 크기에 비례하여 지정

            ## -- 과도한 학습 완화와 중간값 변환 방법 -- ##
            dropout=dropout, activation=get_actfunction(act_function.lower()),
            batch_first=True,  # 여러 입력을 모은 행을 맨 앞에 배치
        )

        ## -- 지정한 횟수만큼 계산 층 연결 -- ##
        self.TransEncoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.pooling_layer = nn.Linear(input_dim, input_dim)

    # 첫 입력 위치의 정보로 전체 입력을 대표
    def forward(self, src):
        sequence = self.TransEncoder(src)[:, 0]

        # 원래 대표 정보와 추가 변환 결과를 함께 반환
        return sequence, self.pooling_layer(sequence)


## -- 분자 입력과 추가 수치 입력의 관계를 계산하는 층 -- ##
class transformerDecoder(nn.Module):
    # 두 입력의 관계 계산부와 최종 예측 층 구성
    def __init__(self, input_dim, num_heads=2, num_layers=18, act_function="relu", dropout=0.1):
        super().__init__()

        ## -- 분자 입력과 추가 입력을 연결할 계산 방법 지정 -- ##
        layer = nn.TransformerDecoderLayer(
            d_model=input_dim, nhead=num_heads,
            dim_feedforward=input_dim * num_heads,  # 중간 계산 크기를 입력 크기에 비례하여 지정

            ## -- 과도한 학습 완화와 중간값 변환 방법 -- ##
            dropout=dropout, activation=get_actfunction(act_function.lower()),
            batch_first=True,  # 여러 입력을 모은 행을 맨 앞에 배치
        )

        ## -- 관계 계산 결과를 최종 예측값으로 축소 -- ##
        self.TransDecoder = nn.TransformerDecoder(layer, num_layers=num_layers)
        self.pooling_layer = nn.Linear(input_dim, input_dim)

        # 중간 계산값을 거쳐 하나의 값으로 변환
        self.decoder1 = nn.Linear(input_dim, 256)
        self.activation1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)
        self.decoder2 = nn.Linear(256, 1)

    # 빈 입력 위치를 제외하고 마지막 실제 위치의 값 선택
    def forward(self, src, mem, attention_mask=None):
        ## -- 길이를 맞추기 위해 추가한 빈 위치를 계산에서 제외 -- ##
        padding_mask = None if attention_mask is None else ~attention_mask.bool()
        hidden = self.TransDecoder(src, mem, tgt_key_padding_mask=padding_mask)

        ## -- 관계 계산 결과를 각 위치의 예측값으로 변환 -- ##
        outputs = self.decoder2(
            self.dropout1(self.activation1(self.decoder1(self.pooling_layer(hidden))))
        )

        ## -- 입력 길이에 따라 달라지는 마지막 실제 위치 계산 -- ##
        index = (
            (attention_mask.sum(-1) - 1)
            if attention_mask is not None
            else torch.full(
                (src.shape[0],), src.shape[1] - 1,
                # 배열 위치를 고르는 정수 번호 사용
                device=src.device, dtype=torch.long,
            )
        )

        # 입력별 대표 위치의 예측값만 반환
        return hidden, outputs[torch.arange(src.shape[0], device=src.device), index]
