import glob
import os
import random
import shutil   # 파일 복사용

# ── 원본 경로 ──
img_dir   = r"C:\Users\jjong\Project_\vision\NEU-DET\dataset\NEU-DET\IMAGES"           # 사진 1,800
label_dir = r"C:\Users\jjong\Project_\vision\NEU-DET\dataset\NEU-DET\convert_to_yolo"  # 라벨 1,800(.txt)

# ── 출력 루트 (YOLO용 새 폴더) ──
out_root = r"C:\Users\jjong\Project_\vision\NEU-DET\dataset\yolo"

# ── YOLO가 요구하는 폴더 4개 만들기 (이미 있으면 그냥 둠) ──
for sub in ["images/train", "images/val", "labels/train", "labels/val"]:
    os.makedirs(os.path.join(out_root, sub), exist_ok=True)

# ── 모든 사진의 '이름만'(확장자 빼고) 목록 만들기 ──
img_paths = glob.glob(os.path.join(img_dir, "*.jpg"))
names = [os.path.splitext(os.path.basename(p))[0] for p in img_paths]  # 'crazing_1' ...

# ── 섞고 80/20 분할 (섞어야 클래스 쏠림 방지) ──
random.seed(42)            # 매번 똑같이 나뉘도록 고정
random.shuffle(names)
split = int(len(names) * 0.8)
train_names = names[:split]   # 앞 80%
val_names   = names[split:]   # 뒤 20%

# ── 한 묶음을 해당 폴더로 복사하는 함수 ──
def copy_set(name_list, subset):          # subset = "train" 또는 "val"
    for name in name_list:
        shutil.copy(os.path.join(img_dir,   name + ".jpg"),
                    os.path.join(out_root, "images", subset, name + ".jpg"))
        shutil.copy(os.path.join(label_dir, name + ".txt"),
                    os.path.join(out_root, "labels", subset, name + ".txt"))

copy_set(train_names, "train")
copy_set(val_names,   "val")
print("train:", len(train_names), " val:", len(val_names))

# ── data.yaml 작성 (YOLO 설명서) ──
yaml_text = """path: C:/Users/jjong/Project_/vision/NEU-DET/dataset/yolo
train: images/train
val: images/val
nc: 6
names: ['crazing', 'inclusion', 'patches', 'pitted_surface', 'rolled-in_scale', 'scratches']
"""
with open(os.path.join(out_root, "data.yaml"), "w") as f:
    f.write(yaml_text)
print("data.yaml 작성 완료")
