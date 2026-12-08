## -- 명령 입력을 받아 청소율 학습 실행 -- ##

from argparse import ArgumentParser

from clearance_ft.modules.training import train_clearance


# 학습 설정과 재개 위치를 읽어 학습 함수에 전달
def main():
    ## -- 설정 파일과 학습 재개 위치 입력 -- ##
    parser = ArgumentParser(description="Train clearance with Hugging Face Trainer")
    parser.add_argument("--config", default="config/1_config_train.json")
    parser.add_argument("--resume_from_checkpoint")

    args = parser.parse_args()

    ## -- 지정한 조건으로 학습 시작 -- ##
    train_clearance(args.config, args.resume_from_checkpoint)


## -- 파일 직접 실행 시 명령 입력 처리 -- ##
if __name__ == "__main__":
    main()
