from ultralytics import YOLO

# 비교할 모델 (n은 이미 완료 → s, m만 남음. n도 다시 하려면 "yolov8n" 추가)
models = ["yolov8s", "yolov8m"]

# 모든 모델 공통 학습 조건 (이걸 고정해야 공정한 비교)
EPOCHS = 50
IMGSZ = 320

if __name__ == '__main__':
    for m in models:                       # 모델 하나씩 순서대로
        model = YOLO(m + ".pt")            # 사전학습 모델에서 시작 (s, m은 자동 다운로드)
        model.train(
            data=r"C:\Users\jjong\Project_\vision\NEU-DET\dataset\yolo\data.yaml",
            epochs=EPOCHS,
            imgsz=IMGSZ,
            device=0,                                              # GPU 사용
            workers=0,                                             # 보조 프로세스 0개 (메모리 부족 방지)
            project=r"C:\Users\jjong\Project_\vision\NEU-DET\experiments",  # 결과 저장 위치 강제
            name=f"{m}_{EPOCHS}_{IMGSZ}",                          # 폴더 이름 = 모델_에폭_이미지크기
        )
