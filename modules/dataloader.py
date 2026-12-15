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
        path = cached_file(model_name, "vocab.txt")

        with open(path, encoding="utf-8") as file:
            vocab = {
                token.rstrip("\n"): index
                for index, token in enumerate(file)
            }

        return BertTokenizer(vocab=vocab, do_lower_case=False)

    ## -- 그 밖의 모델은 저장소의 입력 변환 설정 사용 -- ##
    return AutoTokenizer.from_pretrained(model_name)


## -- 분자별 청소율 예측에 필요한 입력 관리 -- ##
class ClearanceDataset(Dataset):
    def __init__(self, tokenizer, smiles, max_length, labels=None, features=None):
        ## -- 긴 입력만 자르고 빈 위치 추가는 묶음을 만들 때 수행 -- ##
        self.encodings = tokenizer(
            list(smiles), truncation=True,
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

    def __len__(self):
        return len(self.encodings["input_ids"])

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
    def __init__(self,
        chem_tokenizer, prot_tokenizer,
        smiles, sequences,
        chem_max, prot_max,
        labels=None,
    ):
        ## -- 분자 구조와 단백질 서열을 각각 한 번만 번호로 변환 -- ##
        self.chem = chem_tokenizer(
            list(smiles), truncation=True,
            max_length=chem_max, padding=False,
        )
        self.prot = prot_tokenizer(
            list(sequences), truncation=True,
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

        if self.labels is not None and len(self.labels) != len(self):
            raise ValueError("Affinity labels must match compound-major/protein-minor pairs")

    def __len__(self):
        return len(self.chem["input_ids"]) * self.protein_count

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

        if self.labels is not None:
            item["labels"] = self.labels[index]

        return item


## -- 서로 다른 길이의 입력을 한 계산 묶음으로 구성 -- ##
class ClearanceCollator:
    def __init__(self, tokenizer, prot_tokenizer=None):
        self.tokenizer = tokenizer
        self.prot_tokenizer = prot_tokenizer

    def __call__(self, items):
        ## -- 분자 입력의 길이를 맞추고 계산용 배열로 변환 -- ##
        keys = ("input_ids", "attention_mask")

        batch = dict(self.tokenizer.pad(
            [{key: item[key] for key in keys} for item in items], return_tensors="pt",
        ))

        ## -- 결합값 예측에 필요한 단백질 입력을 별도로 길이 맞춤 -- ##
        if self.prot_tokenizer is not None:
            protein = self.prot_tokenizer.pad(
                [{key: item["prot_" + key] for key in keys} for item in items], return_tensors="pt",
            )

            batch.update({"prot_" + key: value for key, value in protein.items()})

        ## -- 이미 길이가 일정한 정답과 추가 수치는 행 방향으로 연결 -- ##
        for key in ("labels", "features"):
            if key in items[0]:
                batch[key] = torch.stack([item[key] for item in items])

        return batch
