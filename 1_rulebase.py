# 룰베이스 결함 검출 - scratches v1
# 흐름: 읽기 → 흑백 → blur → threshold → 윤곽 → 크기 거르기 → 네모

import cv2

# 사진 읽기 (imread는 흑백 사진도 기본 컬러 3채널로 불러옴)
scratches_img = cv2.imread(r"C:\Users\jjong\Project_\vision\NEU-DET\dataset\NEU-DET\IMAGES\scratches_1.jpg")
# 네모 그릴 깨끗한 원본용 사본 (rectangle은 in-place 수정이라 따로 보존)
scratches_img2 = cv2.imread(r"C:\Users\jjong\Project_\vision\NEU-DET\dataset\NEU-DET\IMAGES\scratches_1.jpg")

# 컬러(BGR) → 흑백(1채널). threshold·윤곽은 1채널만 받음
gray_scratches_img = cv2.cvtColor(scratches_img, cv2.COLOR_BGR2GRAY)

# 블러로 자잘한 잡음 뭉갬. (5,5)=흐림 강도(홀수)
blurred_gray_img = cv2.GaussianBlur(gray_scratches_img, (5, 5), 0)

# 이진화: 110보다 밝으면 흰 → 긁힘을 배경에서 분리. (더 내리면 하단 잡음 폭발)
ret, threshold_img = cv2.threshold(blurred_gray_img, 110, 255, cv2.THRESH_BINARY)

# [실험1·미사용] 세로 붓(1×15)으로 dilate=끊긴 긁힘 잇기 → 하단 잡음도 번짐(실패)
kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 15))
dilated_img = cv2.dilate(threshold_img, kernel, iterations=1)

# [실험2·미사용] 적응형 이진화(구역별 문턱). 21=blockSize(홀수), 4=C(민감도) → 점점이만 잡힘
adaptive_img = cv2.adaptiveThreshold(blurred_gray_img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, 4)

# 흰 덩어리 윤곽 추출. 결과 2개(contours, hierarchy=_), 입력은 threshold_img
contours, _ = cv2.findContours(threshold_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
print(len(contours))           # 윤곽 총 개수 (긁힘 + 잡음)
print("==============================")

# 윤곽마다 크기로 진짜 결함만 거르기
for c in contours:
    if cv2.contourArea(c) > 100:                    # 넓이 100 초과만 결함, 작으면 잡음
        x, y, w, h = cv2.boundingRect(c)            # 감싸는 네모 좌표(좌상단 x,y / 너비,높이)
        print("Real_scratches:", cv2.contourArea(c))
        print(x, y, w, h)
        # 원본 사본에 초록 네모: 좌상단(x,y)~우하단(x+w,y+h), 두께 2
        rectangle_img = cv2.rectangle(scratches_img2, (x, y), (x+w, y+h), (0, 255, 0), 2)




# 띄우고 2초 대기. ※ 지금은 adaptive_img라 적응형 결과가 뜸 → 네모 보려면 scratches_img2로
# cv2.imshow("rectangle_img", adaptive_img)
# cv2.waitKey(2000)

# =========================================================================================================

crazing_img = cv2.imread((r"C:\Users\jjong\Project_\vision\NEU-DET\dataset\NEU-DET\IMAGES\crazing_1.jpg"))

gray_crazing_img = cv2.cvtColor(crazing_img, cv2.COLOR_BGR2GRAY)
blurred_crazing_img = cv2.GaussianBlur(gray_crazing_img, (5,5), 0)
ret, threshold_crazing_img = cv2.threshold(blurred_crazing_img, 127, 255, cv2.THRESH_BINARY)
contours_crazing, _ = cv2.findContours(threshold_crazing_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
print(len(contours_crazing))

for c in contours_crazing:
    if cv2.contourArea(c) > 100:
        x, y, w, h = cv2.boundingRect(c)
        print("Real_crazing", cv2.contourArea(c))
        print("crazing 좌표:", x, y, w, h)
        rectangle_crazing_img = cv2.rectangle(crazing_img, (x, y), (x+w, y+h), (0, 255, 0), 2)

cv2.imshow("rectangle_crazing_img", rectangle_crazing_img)
cv2.waitKey(2000)