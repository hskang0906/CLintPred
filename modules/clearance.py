## -- 분자 구조와 추가 수치를 이용한 청소율 예측 모델 -- ##

from torch import nn
import torch
from transformers import BertConfig, BertModel, RobertaConfig, RobertaModel

from clearance_ft.modules.models import (
    make_sequential, regression_output,
    transformerDecoder, transformerEncoder,
)


## -- Lightning MLP와 동일한 분자·효소 특징 결합 -- ##
class clearanceMLPModel(nn.Module):
    # 분자 모델·추가 수치 모델·최종 예측 층 구성
    def __init__(self,
        lr, dropout,  # 갱신 크기와 일부 중간값을 제외할 비율
        model_name, feature_length,  # 분자 모델과 추가 수치 사용 조건
        act_func="relu", initialize_pretrained=True,  # 중간값 변환과 원본 가중치 사용 여부
        chem_config=None, feature_config=None,  # 분자·추가 수치 모델의 저장 구성
        feature_encoding="broadcast",  # 기존 가중치 복원 방식은 유지
    ):
        super().__init__()

        ## -- 저장 구성이 있으면 원본 모델 설정 대신 사용 -- ##
        config = (
            RobertaConfig.from_dict(chem_config)
            if chem_config
            else RobertaConfig.from_pretrained(model_name)
        )

        ## -- 분자 모델의 원본 가중치 사용 여부 선택 -- ##
        self.model = (
            RobertaModel.from_pretrained(model_name, config=config)
            if initialize_pretrained
            else RobertaModel(config)
        )

        self.feature_length = feature_length
        if feature_encoding not in {"broadcast", "linear_projection"}:
            raise ValueError("Unknown numeric feature encoding")
        self.feature_encoding = feature_encoding

        ## -- 가중치와 함께 저장할 모델 재생성 조건 -- ##
        self.model_settings = dict(
            ## -- 예측 방식과 계산 층의 조건 -- ##
            model_type="mlp", lr=lr,
            dropout=dropout, model_name=model_name,
            feature_length=feature_length, act_func=act_func,
            feature_encoding=feature_encoding,

            ## -- 복원 시 원본 가중치 대신 저장된 가중치 사용 -- ##
            initialize_pretrained=False, chem_config=self.model.config.to_dict(),
        )

        ## -- 추가 수치가 있는 모델에만 별도 계산부 구성 -- ##
        if feature_length:
            config = (
                BertConfig.from_dict(feature_config)
                if feature_config
                else BertConfig.from_pretrained("bert-base-cased")
            )

            self.feature_model = BertModel(config)
            self.model_settings["feature_config"] = config.to_dict()
            feature_hidden_size = config.hidden_size
            if feature_encoding == "linear_projection":
                self.feature_projection = nn.Linear(1, feature_hidden_size)
        else:
            # 분자 정보만 사용할 때는 추가 입력 크기 제외
            feature_hidden_size = 0

        ## -- 두 입력의 크기를 합쳐 단계적으로 하나의 값으로 축소 -- ##
        hidden_size = self.model.config.hidden_size + feature_hidden_size

        self.output_decoder1 = make_sequential(hidden_size, 512, act_func, dropout)
        self.output_decoder2 = make_sequential(512, 256, act_func, dropout)
        self.output_decoder3 = make_sequential(256, 32, act_func, dropout)
        self.out_layers = nn.Linear(32, 1)

    # 분자 구조와 추가 수치를 같은 모델 계산에 사용할 정보로 변환
    def encode_inputs(self, input_ids, attention_mask, features):
        ## -- 빈 입력 위치를 제외하여 분자 구조 정보 계산 -- ##
        hidden = self.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state

        feature_hidden = None

        ## -- 추가 수치가 필요한 모델의 입력 형태 확인 -- ##
        if self.feature_length:
            if features is None or features.shape != (input_ids.shape[0], self.feature_length):
                raise ValueError(f"Expected {self.feature_length} features per SMILES")

            # 여러 장치에 복제된 모델에서도 읽을 수 있는 가중치로 자료형 확인
            dtype = self.feature_model.embeddings.position_embeddings.weight.dtype

            ## -- 선택한 방식으로 수치 입력 표현 생성 -- ##
            scalar = features.to(dtype).unsqueeze(-1)
            if self.feature_encoding == "linear_projection":
                embedded = self.feature_projection(scalar)
            else:
                # Lightning과 같이 위치별 값 하나를 BERT의 위치·유형 벡터에 더함
                embedded = scalar

            feature_hidden = self.feature_model(inputs_embeds=embedded).last_hidden_state

        # 분자 정보만 사용하는 모델에 추가 수치가 들어오면 중단
        elif features is not None and features.shape[-1]:
            raise ValueError("This model was configured without features")

        return hidden, feature_hidden

    # 두 입력의 대표 정보를 결합하여 청소율과 학습 오차 계산
    def forward(self, input_ids, attention_mask=None, features=None, labels=None):
        ## -- 분자 정보와 추가 수치 정보 계산 -- ##
        hidden, feature_hidden = self.encode_inputs(input_ids, attention_mask, features)
        outputs = hidden[:, 0]

        # 효소별 결합값을 각각 BERT에 통과시킨 뒤 표현 벡터의 평균과 분자 CLS 결합
        if feature_hidden is not None:
            outputs = torch.cat((outputs, feature_hidden.mean(1)), dim=-1)

        ## -- 세 계산 층을 거쳐 최종 청소율 계산 -- ##
        outputs = self.output_decoder3(self.output_decoder2(self.output_decoder1(outputs)))

        # 정답이 있는 경우에만 학습 오차를 함께 반환
        return regression_output(self.out_layers(outputs).squeeze(-1), labels)


## -- 분자 정보와 추가 수치 간 관계를 종합하는 예측 모델 -- ##
class clearanceEncoderModel(clearanceMLPModel):
    # 공통 입력 모델을 유지하고 관계 종합 방식으로 예측부 교체
    def __init__(self,
        lr, dropout,  # 갱신 크기와 일부 중간값을 제외할 비율
        model_name, feature_length,  # 분자 모델과 추가 수치 사용 조건
        act_func="relu", initialize_pretrained=True,  # 중간값 변환과 원본 가중치 사용 여부
        chem_config=None, feature_config=None,  # 분자·추가 수치 모델의 저장 구성
        num_heads=2, num_layers=18,  # 관계 계산을 나눌 수와 반복 층수
        feature_encoding="broadcast",
    ):
        ## -- 분자·추가 수치 입력을 처리하는 공통 계산부 준비 -- ##
        super().__init__(
            lr, dropout,  # 갱신 크기와 일부 중간값을 제외할 비율
            model_name, feature_length,  # 분자 모델과 추가 수치 사용 조건
            act_func, initialize_pretrained=initialize_pretrained,
            chem_config=chem_config, feature_config=feature_config, feature_encoding=feature_encoding,
        )

        ## -- 두 정보를 한 입력으로 연결할 수 있는 크기인지 확인 -- ##
        if (
            feature_length  # 추가 수치를 사용하는 경우에만 크기 일치 검사
            and self.feature_model.config.hidden_size != self.model.config.hidden_size
        ):
            raise ValueError("Chemical and feature hidden sizes must match for the encoder")

        # 공통 모델에서 만든 기본 예측 층은 사용하지 않으므로 제거
        del self.output_decoder1, self.output_decoder2, self.output_decoder3, self.out_layers

        ## -- 입력 사이의 관계를 종합할 계산 층 구성 -- ##
        self.transformerEncoder = transformerEncoder(
            self.model.config.hidden_size, num_heads,
            num_layers, act_func,
            dropout,
        )

        ## -- 종합한 대표 정보를 하나의 청소율로 변환 -- ##
        self.output_layer = nn.Sequential(
            nn.Linear(self.model.config.hidden_size, 256), nn.Linear(256, 1),
        )

        # 저장 후 동일한 관계 계산부를 재생성할 조건 기록
        self.model_settings.update(model_type="encoder", num_heads=num_heads, num_layers=num_layers)

    # 분자·추가 수치의 관계를 종합한 대표값으로 청소율 계산
    def forward(self, input_ids, attention_mask=None, features=None, labels=None):
        ## -- 분자의 대표 정보 뒤에 추가 수치 정보 연결 -- ##
        hidden, feature_hidden = self.encode_inputs(input_ids, attention_mask, features)
        src = hidden[:, :1]

        if feature_hidden is not None:
            src = torch.cat((src, feature_hidden), dim=1)

        ## -- 연결한 입력의 관계를 계산하고 대표 정보 선택 -- ##
        sequence, _ = self.transformerEncoder(src)

        return regression_output(self.output_layer(sequence).squeeze(-1), labels)


## -- 분자 구조가 추가 수치와 맺는 관계로 값 예측 -- ##
class clearanceDecoderModel(clearanceMLPModel):
    # 추가 수치를 참조하는 관계 계산 방식으로 예측부 교체
    def __init__(self,
        lr, dropout,  # 갱신 크기와 일부 중간값을 제외할 비율
        model_name, feature_length,  # 분자 모델과 추가 수치 사용 조건
        act_func="relu", initialize_pretrained=True,  # 중간값 변환과 원본 가중치 사용 여부
        chem_config=None, feature_config=None,  # 분자·추가 수치 모델의 저장 구성
        num_heads=2, num_layers=18,  # 관계 계산을 나눌 수와 반복 층수
        feature_encoding="broadcast",
    ):
        ## -- 이 예측 방식에 필요한 추가 수치 사용 여부 확인 -- ##
        if not feature_length:
            raise ValueError("Decoder requires numeric features")

        ## -- 분자·추가 수치 입력을 처리하는 공통 계산부 준비 -- ##
        super().__init__(
            lr, dropout,  # 갱신 크기와 일부 중간값을 제외할 비율
            model_name, feature_length,  # 분자 모델과 추가 수치 사용 조건
            act_func, initialize_pretrained=initialize_pretrained,
            chem_config=chem_config, feature_config=feature_config, feature_encoding=feature_encoding,
        )

        ## -- 분자와 추가 수치의 정보 크기 일치 확인 -- ##
        if self.feature_model.config.hidden_size != self.model.config.hidden_size:
            raise ValueError("Chemical and feature hidden sizes must match for the decoder")

        # 기본 예측 층을 제거하여 중복된 예측부 사용 방지
        del self.output_decoder1, self.output_decoder2, self.output_decoder3, self.out_layers

        ## -- 분자와 추가 수치 사이의 관계를 계산할 예측부 구성 -- ##
        self.transformerdecoder = transformerDecoder(
            self.model.config.hidden_size, num_heads,
            num_layers, act_func,
            dropout,
        )

        # 저장 후 동일한 관계 계산부를 재생성할 조건 기록
        self.model_settings.update(model_type="decoder", num_heads=num_heads, num_layers=num_layers)

    # 분자 정보에서 추가 수치를 참조하여 청소율 계산
    def forward(self, input_ids, attention_mask=None, features=None, labels=None):
        ## -- 두 종류의 입력 정보를 각각 계산 -- ##
        hidden, feature_hidden = self.encode_inputs(input_ids, attention_mask, features)

        ## -- 빈 분자 위치를 제외하며 두 입력 사이의 관계 계산 -- ##
        _, outputs = self.transformerdecoder(hidden, feature_hidden, attention_mask)

        return regression_output(outputs.squeeze(-1), labels)


# 설정에 지정한 청소율 예측 방식으로 모델 생성
def build_clearance_model(settings):
    ## -- 원본 설정을 바꾸지 않고 예측 방식 이름 분리 -- ##
    settings = dict(settings)
    model_type = settings.pop("model_type", "mlp").lower()

    ## -- 예측 방식과 실제 구현 연결 -- ##
    classes = {
        "mlp": clearanceMLPModel,
        "encoder": clearanceEncoderModel,
        "decoder": clearanceDecoderModel,
    }

    return classes[model_type](**settings)
