## -- 약물과 단백질의 정보를 결합하여 결합값 예측 -- ##

from torch import nn
import torch
from transformers import BertConfig, BertModel, RobertaConfig, RobertaModel

from clearance_ft.modules.models import regression_output


## -- 약물·단백질 결합값을 계산하는 공통 모델 -- ##
class BiomarkerModel(nn.Module):
    # 두 입력 모델과 결합값 계산 층 구성
    def __init__(self,
        lr, dropout,  # 갱신 크기와 일부 중간값을 제외할 비율
        layer_features,  # 결합값 계산 층의 크기
        drug_model_name, prot_model_name,  # 분자·단백질 원본 모델
        d_pretrained=True, p_pretrained=True,  # 기존 학습 가중치 사용 여부
        drug_config=None, prot_config=None,  # 저장된 내부 모델 구성
        protein_layers=18, model_type="biomarker",  # 유지할 층수와 계산 방식
    ):
        super().__init__()

        ## -- 저장된 구성이 있으면 원래 모델 설정 대신 사용 -- ##
        d_config = (
            RobertaConfig.from_dict(drug_config)
            if drug_config
            else RobertaConfig.from_pretrained(drug_model_name)
        )
        p_config = (
            BertConfig.from_dict(prot_config)
            if prot_config
            else BertConfig.from_pretrained(prot_model_name)
        )

        ## -- 약물·단백질 모델의 초기 가중치 선택 -- ##
        self.d_model = (
            RobertaModel.from_pretrained(drug_model_name, config=d_config)
            if d_pretrained
            else RobertaModel(d_config)
        )
        self.p_model = (
            BertModel.from_pretrained(prot_model_name, config=p_config)
            if p_pretrained
            else BertModel(p_config)
        )

        ## -- 단백질 모델에서 실제로 사용할 계산 층만 유지 -- ##
        depth = min(protein_layers, len(self.p_model.encoder.layer))
        self.p_model.encoder.layer = nn.ModuleList(list(self.p_model.encoder.layer[:depth]))
        self.p_model.config.num_hidden_layers = depth

        ## -- 두 모델의 출력 크기에 맞춘 결합값 계산 층 준비 -- ##
        width = d_config.hidden_size + p_config.hidden_size
        layers = []

        # 지정한 크기 순서대로 계산 층 추가
        for index, size in enumerate(layer_features[:-1]):
            layers.append(nn.Linear(width, size))

            # 기본 모델의 마지막 중간 층에서만 출력 범위 제한
            layers.append(
                nn.Tanh()
                if model_type == "biomarker" and index == len(layer_features) - 2
                else nn.ReLU()
            )

            # 일부 계산값을 제외하여 특정 입력에 대한 과도한 학습 완화
            layers.append(nn.Dropout(dropout))
            width = size

        # 중간 계산 결과를 최종 결합값으로 변환
        layers.append(nn.Linear(width, layer_features[-1]))
        self.decoder = nn.Sequential(*layers)

        ## -- 가중치를 불러올 때 필요한 실제 모델 구성 기록 -- ##
        self.model_settings = dict(
            ## -- 결합값 계산 층의 크기와 학습 조건 -- ##
            lr=lr, dropout=dropout,
            layer_features=list(layer_features),

            ## -- 약물·단백질 모델의 원본 식별자 -- ##
            drug_model_name=drug_model_name, prot_model_name=prot_model_name,

            ## -- 저장 가중치를 덮어쓰지 않도록 원본 가중치 읽기 해제 -- ##
            d_pretrained=False, p_pretrained=False,

            ## -- 실제 사용한 내부 구성과 단백질 계산 층수 -- ##
            drug_config=d_config.to_dict(), prot_config=self.p_model.config.to_dict(),
            protein_layers=depth, model_type=model_type,
        )

    # 이전 버전에서만 사용한 항목을 제외하고 가중치 복원
    def load_state_dict(self, state_dict, strict=True, assign=False):
        ## -- 현재 모델에서 저장하지 않는 위치 번호 항목 제외 -- ##
        obsolete = {"d_model.embeddings.position_ids", "p_model.embeddings.position_ids"}
        state_dict = {
            key: value
            for key, value in state_dict.items()
            if key not in obsolete
        }

        # 나머지 가중치는 요청한 일치 검사 조건으로 복원
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    # 약물·단백질의 대표 정보를 합쳐 결합값과 학습 오차 계산
    def forward(self,
        input_ids, attention_mask=None,  # 분자 입력 번호와 빈 위치 구분
        prot_input_ids=None, prot_attention_mask=None,  # 단백질 입력 번호와 빈 위치 구분
        labels=None,  # 정답이 있을 때만 학습 오차 계산
    ):
        ## -- 각 입력의 첫 위치에서 대표 정보 추출 -- ##
        drug = self.d_model(
            input_ids=input_ids, attention_mask=attention_mask,
        ).last_hidden_state[:, 0]

        protein = self.p_model(
            input_ids=prot_input_ids, attention_mask=prot_attention_mask,
        ).last_hidden_state[:, 0]

        ## -- 두 대표 정보를 연결하여 결합값 계산 -- ##
        logits = self.decoder(torch.cat((drug, protein), dim=-1)).squeeze(-1)

        # 정답이 있는 경우에만 학습 오차를 함께 반환
        return regression_output(logits, labels)


## -- 중간 계산값의 범위를 제한하지 않는 결합 예측 모델 -- ##
class BindingAffinityModel(BiomarkerModel):
    # 결합 예측용 계산 방식으로 공통 모델 초기화
    def __init__(self, *args, **kwargs):
        kwargs["model_type"] = "binding_affinity"

        super().__init__(*args, **kwargs)
