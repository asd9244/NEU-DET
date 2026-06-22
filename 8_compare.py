from ultralytics import YOLO
import os
import csv

# 비교할 실험 폴더들 (experiments 안)
base = r"C:\Users\jjong\Project_\vision\NEU-DET\experiments"
data = r"C:\Users\jjong\Project_\vision\NEU-DET\dataset\yolo\data.yaml"
models = ["yolov8n_50_320", "yolov8s_50_320", "yolov8m_50_320"]

rows = []
for name in models:
    weights = os.path.join(base, name, "weights", "best.pt")
    model = YOLO(weights)                                  # 학습된 모델 불러오기
    metrics = model.val(data=data, imgsz=320, device=0, workers=0)  # val 데이터로 평가

    # 클래스별 mAP50 뽑기 (crazing이 0번 클래스)
    ap50 = {}
    for i, c in enumerate(metrics.box.ap_class_index):
        ap50[model.names[c]] = float(metrics.box.ap50[i])

    size_mb = os.path.getsize(weights) / 1e6               # 모델 파일 크기(MB)

    rows.append({
        "model": name,
        "mAP50": round(float(metrics.box.map50), 3),       # 전체 정확도(50% 겹침 기준)
        "mAP50-95": round(float(metrics.box.map), 3),      # 더 빡센 정확도
        "crazing_mAP50": round(ap50.get("crazing", 0), 3),     # 제일 어려운 결함
        "scratches_mAP50": round(ap50.get("scratches", 0), 3), # 제일 쉬운 결함
        "inference_ms": round(float(metrics.speed["inference"]), 2),  # 1장 검사 속도(ms)
        "size_MB": round(size_mb, 1),                      # 모델 크기
    })

# CSV로 저장 (results 폴더)
out = r"C:\Users\jjong\Project_\vision\NEU-DET\results\compare.csv"
with open(out, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

# 화면에도 표로 출력
print(f"\n{'model':<18}{'mAP50':>8}{'mAP50-95':>10}{'crazing':>9}{'scratch':>9}{'ms':>8}{'MB':>7}")
for r in rows:
    print(f"{r['model']:<18}{r['mAP50']:>8}{r['mAP50-95']:>10}{r['crazing_mAP50']:>9}{r['scratches_mAP50']:>9}{r['inference_ms']:>8}{r['size_MB']:>7}")
print("\nsaved:", out)
