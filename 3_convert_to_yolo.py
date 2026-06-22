import xml.etree.ElementTree as ET   # XML 파싱용
import glob                          # 파일 목록 패턴 검색용
import os                            # 경로/파일명 조작용

# ANNOTATIONS 폴더의 .xml 1,800개 전체 경로를 리스트로 가져옴
xml_files = glob.glob(r"C:\Users\jjong\Project_\vision\NEU-DET\dataset\NEU-DET\ANNOTATIONS\*xml")
# 변환한 .txt를 저장할 폴더
output_dir = r"C:\Users\jjong\Project_\vision\NEU-DET\dataset\NEU-DET\convert_to_yolo"


# 결함 6종류를 번호로 지정하는 딕셔너리 (data.yaml과 순서 일치 필요)
class_map = {
    "crazing" : 0,
    "inclusion" : 1,
    "patches" : 2,
    "pitted_surface" : 3,
    "rolled-in_scale" : 4,
    "scratches" : 5,
}

for xml_path in xml_files:                          # XML 파일 하나씩
    filename = os.path.basename(xml_path)           # 경로에서 파일명만 (crazing_1.xml)
    txt_name = filename.replace(".xml", ".txt")     # 확장자 .xml → .txt
    txt_path = os.path.join(output_dir, txt_name)   # 출력 폴더 + 파일명 = 저장 경로

    tree = ET.parse(xml_path)                       # 이 XML 파싱
    root = tree.getroot()                           # 뿌리 태그(<annotation>)
    width = root.find('size').find('width').text    # 이미지 너비 (문자열)
    width = int(width)                              # 계산 위해 숫자로
    height = root.find('size').find('height').text  # 이미지 높이 (문자열)
    xml_object = root.findall('object')             # 결함 객체들 전부 (리스트)
    height = int(height)                            # 계산 위해 숫자로

    xml_lines = []                                  # 이 파일의 라벨 줄들을 담을 통 (파일마다 새로)

    for obj in xml_object:                          # 이 파일 안의 결함 하나씩
        name = obj.find('name').text                # 결함 이름 (예: scratches)
        xmin = obj.find('bndbox').find('xmin').text # 박스 좌측 x (문자열)
        ymin = obj.find('bndbox').find('ymin').text # 박스 상단 y
        xmax = obj.find('bndbox').find('xmax').text # 박스 우측 x
        ymax = obj.find('bndbox').find('ymax').text # 박스 하단 y

        # text로 받은 수치는 string이므로 계산을 위해 변환
        xmin = int(xmin)
        ymin = int(ymin)
        xmax = int(xmax)
        ymax = int(ymax)

        x_center = (xmin + xmax) / 2 / width        # 박스 중심 x (0~1 비율)
        y_center = (ymin + ymax) / 2/ height        # 박스 중심 y (0~1 비율)
        box_width = (xmax - xmin) / width           # 박스 너비 (0~1 비율)
        box_height = (ymax - ymin) / height         # 박스 높이 (0~1 비율)

        class_id = class_map[name]                  # 이름 → 클래스 번호

        # YOLO 라벨 한 줄: 클래스 중심x 중심y 너비 높이
        xml_line = f"{class_id} {x_center} {y_center} {box_width} {box_height}"
        xml_lines.append(xml_line)                  # 통에 줄 추가

    with open(txt_path, "w") as f:                  # 저장 경로에 쓰기 모드로 열고
        f.write("\n".join(xml_lines))               # 줄들을 줄바꿈으로 이어 저장

print("Finished")
