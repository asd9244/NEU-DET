from ultralytics import YOLO

if __name__ == '__main__':
    # 학습 끝난 모델(결과물) 불러오기
    model = YOLO(r"C:\Users\jjong\Project_\vision\NEU-DET\experiments\yolov8s_50_320\weights\best.pt")

    # val 폴더 사진들에 대해 결함 검출 실행 (결과 이미지 저장)
    model.predict(
        source=r"C:\Users\jjong\Project_\vision\NEU-DET\dataset\yolo\images\val",
        save=True,      # 박스 그린 결과를 이미지로 저장
        device=0,       # GPU 사용
        conf=0.25,      # 확신도 0.25 이상만 박스 표시
    )
