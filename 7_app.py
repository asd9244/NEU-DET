import streamlit as st
from ultralytics import YOLO
from PIL import Image

# 모델은 한 번만 불러오도록 캐시 (매번 새로고침해도 재로딩 안 함)
@st.cache_resource
def load_model():
    return YOLO(r"C:\Users\jjong\Project_\vision\NEU-DET\experiments\yolov8s_50_320\weights\best.pt")

model = load_model()

# 화면 제목
st.title("철판 표면 결함 검출")

# 파일 업로드 버튼
uploaded = st.file_uploader("검사할 사진을 올리세요", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    # 업로드한 파일을 이미지로 열기
    image = Image.open(uploaded)

    # AI 검출 실행
    results = model.predict(image, conf=0.25, device=0)
    result = results[0]   # 사진 1장이니 결과도 1개

    # 박스 그려진 결과 이미지 (plot()은 BGR 배열을 돌려줌)
    annotated = result.plot()

    # 원본 / 결과 나란히 표시
    col1, col2 = st.columns(2)
    col1.image(image, caption="원본")
    col2.image(annotated, channels="BGR", caption="검출 결과")

    # 검출된 결함 목록 텍스트로 표시
    st.subheader("검출된 결함")
    if len(result.boxes) == 0:
        st.write("검출된 결함 없음")
    else:
        for box in result.boxes:
            name = model.names[int(box.cls)]   # 클래스 번호 → 이름
            conf = float(box.conf)             # 확신도
            st.write(f"- {name}  ({conf:.2f})")
