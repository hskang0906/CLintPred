## -- 모델 입력 준비와 묶음별 길이 맞춤 -- ##

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer, BertTokenizer
from transformers.utils import cached_file


# 모델이 사용하는 입력 변환 도구 준비
def build_tokenizer(model_name):
    ## -- 단백질 모델의 원본 단어 목록 사용 -- ##
    if model_name == "Rostlab/prot_bert_bfd":
        # 원본 저장소에서 제공하는 단어 목록 파일 읽기
        path = cached_file(model_name, "vocab.txt")

        with open(path, encoding="utf-8") as file:
            vocab = {
                token.rstrip("\n"): index
                for index, token in enumerate(file)
            }

        # 단백질 기호의 대소문자를 유지하여 번호 변환
        return BertTokenizer(vocab=vocab, do_lower_case=False)

    ## -- 그 밖의 모델은 저장소의 입력 변환 설정 사용 -- ##
    return AutoTokenizer.from_pretrained(model_name)


## -- 분자별 청소율 예측에 필요한 입력 관리 -- ##
class ClearanceDataset(Dataset):
    # 분자 구조를 번호로 바꾸고 정답·추가 수치와 연결
    def __init__(self, tokenizer, smiles, max_length, labels=None, features=None):
        ## -- 긴 입력만 자르고 빈 위치 추가는 묶음을 만들 때 수행 -- ##
        self.encodings = tokenizer(
            # 모델이 받을 수 있는 길이를 넘는 뒷부분 제외
            list(smiles), truncation=True,
            # 개별 저장 단계에서는 길이를 맞추지 않기
            max_length=max_length, padding=False,
        )

        ## -- 정답과 추가 수치를 모델 계산용 실수 배열로 보관 -- ##
        self.labels = (
            None
            if labels is None
            else torch.tensor(np.asarray(labels), dtype=torch.float32)
        )
        self.features = (
            None
            if features is None
            else torch.tensor(np.asarray(features), dtype=torch.float32)
        )

        ## -- 분자 입력과 나머지 값의 행 수 일치 확인 -- ##
        for values in (self.labels, self.features):
            if values is not None and len(values) != len(self):
                raise ValueError("Inputs, labels and features must have the same row count")

        # 추가 수치는 분자별 한 행으로 구성된 표만 허용
        if self.features is not None and self.features.ndim != 2:
            raise ValueError("Features must be a two-dimensional array")

    # 학습 도구에 전체 분자 입력 수 제공
    def __len__(self):
        return len(self.encodings["input_ids"])

    # 지정한 분자의 구조·정답·추가 수치를 한 입력으로 반환
    def __getitem__(self, index):
        ## -- 모델에서 사용하는 입력 번호와 유효 위치만 선택 -- ##
        item = {
            key: values[index]
            for key, values in self.encodings.items()
            if key in {"input_ids", "attention_mask"}
        }

        ## -- 제공된 값만 연결하여 학습과 예측에서 함께 사용 -- ##
        if self.labels is not None:
            item["labels"] = self.labels[index]

        if self.features is not None:
            item["features"] = self.features[index]

        return item


## -- 모든 분자·단백질 조합을 복제하지 않고 관리 -- ##
class BiomarkerDataset(Dataset):
    # 분자와 단백질 입력을 따로 보관하고 조합 순서 정의
    def __init__(self,
        chem_tokenizer, prot_tokenizer,
        smiles, sequences,
        chem_max, prot_max,  # 분자·단백질 입력의 최대 길이
        labels=None,
    ):
        ## -- 분자 구조와 단백질 서열을 각각 한 번만 번호로 변환 -- ##
        self.chem = chem_tokenizer(
            # 모델이 받을 수 있는 길이를 넘는 뒷부분 제외
            list(smiles), truncation=True,
            # 개별 저장 단계에서는 길이를 맞추지 않기
            max_length=chem_max, padding=False,
        )
        self.prot = prot_tokenizer(
            # 모델이 받을 수 있는 길이를 넘는 뒷부분 제외
            list(sequences), truncation=True,
            # 개별 저장 단계에서는 길이를 맞추지 않기
            max_length=prot_max, padding=False,
        )

        ## -- 분자 하나와 연결할 단백질 수 확인 -- ##
        self.protein_count = len(self.prot["input_ids"])

        if not self.protein_count:
            raise ValueError("At least one protein reference is required")

        ## -- 조합 순서에 맞춰 학습용 정답을 일렬로 보관 -- ##
        self.labels = (
            None
            if labels is None
            else torch.tensor(np.asarray(labels), dtype=torch.float32).reshape(-1)
        )

        # 분자 우선·단백질 순서의 전체 조합 수와 정답 수 일치 확인
        if self.labels is not None and len(self.labels) != len(self):
            raise ValueError("Affinity labels must match compound-major/protein-minor pairs")

    # 분자 수와 단백질 수의 곱으로 전체 조합 수 제공
    def __len__(self):
        return len(self.chem["input_ids"]) * self.protein_count

    # 전체 조합 번호에서 필요한 분자·단백질 한 쌍만 선택
    def __getitem__(self, index):
        ## -- 조합을 복제하지 않고 나눗셈으로 각 입력 위치 계산 -- ##
        chem_index, prot_index = divmod(index, self.protein_count)

        ## -- 같은 분자와 단백질의 입력 번호·유효 위치 연결 -- ##
        item = {
            key: self.chem[key][chem_index]
            for key in ("input_ids", "attention_mask")
        }
        item.update({
            "prot_" + key: self.prot[key][prot_index]
            for key in ("input_ids", "attention_mask")
        })

        # 정답을 제공한 학습 입력에만 정답값 추가
        if self.labels is not None:
            item["labels"] = self.labels[index]

        return item


## -- 서로 다른 길이의 입력을 한 계산 묶음으로 구성 -- ##
class ClearanceCollator:
    # 분자와 단백질의 길이 맞춤에 사용할 도구 보관
    def __init__(self, tokenizer, prot_tokenizer=None):
        self.tokenizer = tokenizer
        self.prot_tokenizer = prot_tokenizer

    # 각 묶음의 가장 긴 입력에 맞춰 빈 위치 추가
    def __call__(self, items):
        ## -- 분자 입력의 길이를 맞추고 계산용 배열로 변환 -- ##
        keys = ("input_ids", "attention_mask")

        batch = dict(self.tokenizer.pad(
            # 길이 맞춤이 끝난 값을 모델 계산용 배열로 변환
            [{key: item[key] for key in keys} for item in items], return_tensors="pt",
        ))

        ## -- 결합값 예측에 필요한 단백질 입력을 별도로 길이 맞춤 -- ##
        if self.prot_tokenizer is not None:
            protein = self.prot_tokenizer.pad(
                # 길이 맞춤이 끝난 값을 모델 계산용 배열로 변환
                [{key: item["prot_" + key] for key in keys} for item in items], return_tensors="pt",
            )

            # 분자 입력과 구별할 수 있도록 단백질 입력 이름 유지
            batch.update({"prot_" + key: value for key, value in protein.items()})

        ## -- 이미 길이가 일정한 정답과 추가 수치는 행 방향으로 연결 -- ##
        for key in ("labels", "features"):
            if key in items[0]:
                batch[key] = torch.stack([item[key] for item in items])

        return batch
