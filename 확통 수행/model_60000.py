import os
import re
import numpy as np
import pandas as pd

from PIL import Image, ImageFilter
from scipy.ndimage import center_of_mass

from sklearn.datasets import fetch_openml
from sklearn.svm import SVC

from skimage.feature import hog
from skimage.filters import threshold_otsu

# =====================================
# 설정
# =====================================
TRAIN_PER_DIGIT = 6000
RESULT_FILE = "result_60000.csv"
DATA_FOLDER = "handwriting_data"

# =====================================
# HOG 설정
# =====================================
HOG_PARAMS = {
    "orientations": 9,
    "pixels_per_cell": (4, 4),
    "cells_per_block": (2, 2),
    "block_norm": "L2-Hys"
}

# =====================================
# MNIST 불러오기
# =====================================
print("MNIST 데이터 불러오는 중...")

mnist = fetch_openml('mnist_784', version=1)

X = mnist.data.to_numpy()
y = mnist.target.astype(int).to_numpy()

# =====================================
# 숫자별 랜덤 추출
# =====================================
train_indices = []

for digit in range(10):

    digit_indices = np.where(y == digit)[0]

    digit_indices = np.random.permutation(
        digit_indices
    )

    train_indices.extend(
        digit_indices[:TRAIN_PER_DIGIT]
    )

# =====================================
# 학습 데이터 생성
# =====================================
X_train_raw = X[train_indices]
y_train = y[train_indices]

print(f"총 학습 데이터 수: {len(X_train_raw)}")

# =====================================
# HOG 특징 추출 함수
# =====================================
def extract_hog_features(image_array):

    image_2d = image_array.reshape(28, 28)

    features = hog(
        image_2d,
        orientations=HOG_PARAMS["orientations"],
        pixels_per_cell=HOG_PARAMS["pixels_per_cell"],
        cells_per_block=HOG_PARAMS["cells_per_block"],
        block_norm=HOG_PARAMS["block_norm"]
    )

    return features

# =====================================
# 학습 데이터 HOG 변환
# =====================================
print("HOG 특징 추출 중...")

X_train_hog = []

for img in X_train_raw:

    img = img.astype(np.float32) / 255.0

    hog_feature = extract_hog_features(img)

    X_train_hog.append(hog_feature)

X_train_hog = np.array(X_train_hog)

# =====================================
# SVM 모델 생성
# =====================================
print("SVM 모델 학습 중...")

model = SVC(
    kernel='rbf',
    gamma='scale'
)

model.fit(
    X_train_hog,
    y_train
)

# =====================================
# MNIST 테스트셋 평가
# =====================================
print("MNIST 테스트셋 평가 중...")

test_mask = np.ones(len(y), dtype=bool)

test_mask[train_indices] = False

X_test_raw = X[test_mask][:1000]
y_test = y[test_mask][:1000]

X_test_hog = []

for img in X_test_raw:

    img = img.astype(np.float32) / 255.0

    hog_feature = extract_hog_features(img)

    X_test_hog.append(hog_feature)

X_test_hog = np.array(X_test_hog)

mnist_accuracy = model.score(
    X_test_hog,
    y_test
)

print(
    f"MNIST 테스트 정확도: "
    f"{mnist_accuracy:.2%}"
)

# =====================================
# 이미지 전처리 함수
# =====================================
def preprocess_image(image_path):

    # 이미지 불러오기
    img = Image.open(image_path).convert('L')

    # 가우시안 블러
    img = img.filter(
        ImageFilter.GaussianBlur(1)
    )

    img_array = np.array(img)

    # =================================
    # 오츠 이진화
    # =================================
    threshold = threshold_otsu(
        img_array
    )

    img_array = np.where(
        img_array > threshold,
        0,
        255
    ).astype(np.uint8)

    # =================================
    # 선 굵기 보정
    # =================================
    temp_img = Image.fromarray(img_array)

    temp_img = temp_img.filter(
        ImageFilter.MaxFilter(3)
    )

    img_array = np.array(temp_img)

    # =================================
    # Bounding Box 찾기
    # =================================
    coords = np.argwhere(img_array > 0)

    if len(coords) == 0:

        return np.zeros(
            (1, 784),
            dtype=np.float32
        )

    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)

    cropped = img_array[
        y_min:y_max+1,
        x_min:x_max+1
    ]

    # =================================
    # 비율 유지 resize
    # =================================
    cropped_img = Image.fromarray(cropped)

    width, height = cropped_img.size

    ratio = 20.0 / max(width, height)

    new_width = max(
        1,
        int(width * ratio)
    )

    new_height = max(
        1,
        int(height * ratio)
    )

    resized_img = cropped_img.resize(
        (new_width, new_height),
        Image.Resampling.LANCZOS
    )

    resized_array = np.array(resized_img)

    # =================================
    # 28x28 중앙 배치
    # =================================
    canvas = np.zeros(
        (28, 28),
        dtype=np.float32
    )

    y_start = (
        28 - new_height
    ) // 2

    x_start = (
        28 - new_width
    ) // 2

    canvas[
        y_start:y_start+new_height,
        x_start:x_start+new_width
    ] = resized_array

    # =================================
    # 무게 중심 중앙 정렬
    # =================================
    cy, cx = center_of_mass(canvas)

    if not (
        np.isnan(cy)
        or np.isnan(cx)
    ):

        shift_y = int(
            round(14.0 - cy)
        )

        shift_x = int(
            round(14.0 - cx)
        )

        canvas = np.roll(
            canvas,
            shift_y,
            axis=0
        )

        canvas = np.roll(
            canvas,
            shift_x,
            axis=1
        )

    # =================================
    # 정규화
    # =================================
    canvas = canvas / 255.0

    return canvas.reshape(1, -1)

# =====================================
# 결과 저장 변수
# =====================================
total_correct = 0
total_samples = 0

digit_stats = {}

for i in range(10):

    digit_stats[i] = {
        "correct": 0,
        "wrong": 0
    }

# =====================================
# 손글씨 테스트
# =====================================
print("손글씨 테스트 진행 중...")

if not os.path.exists(DATA_FOLDER):

    print(
        f"오류: "
        f"'{DATA_FOLDER}' 폴더가 없습니다."
    )

else:

    for file in sorted(
        os.listdir(DATA_FOLDER)
    ):

        if not file.endswith(".png"):
            continue

        # 파일명 마지막 숫자 추출
        match = re.search(
            r'(\d)(?=\.png$)',
            file
        )

        if not match:
            continue

        true_label = int(
            match.group(1)
        )

        image_path = os.path.join(
            DATA_FOLDER,
            file
        )

        # 이미지 전처리
        img_array = preprocess_image(
            image_path
        )

        # HOG 특징 추출
        hog_feature = extract_hog_features(
            img_array[0]
        )

        hog_feature = hog_feature.reshape(1, -1)

        # 예측
        prediction = model.predict(
            hog_feature
        )[0]

        total_samples += 1

        # 결과 저장
        if prediction == true_label:

            total_correct += 1

            digit_stats[
                true_label
            ]["correct"] += 1

        else:

            digit_stats[
                true_label
            ]["wrong"] += 1

# =====================================
# 결과 CSV 저장
# =====================================
if total_samples > 0:

    final_results = []

    final_results.append({
        "category":
        "mnist_test_accuracy",

        "value":
        round(
            mnist_accuracy * 100,
            2
        )
    })

    final_results.append({
        "category":
        "total_correct",

        "value":
        total_correct
    })

    final_results.append({
        "category":
        "total_wrong",

        "value":
        total_samples - total_correct
    })

    final_results.append({
        "category":
        "total_accuracy",

        "value":
        round(
            (
                total_correct
                / total_samples
            ) * 100,
            2
        )
    })

    for i in range(10):

        final_results.append({
            "category":
            f"digit_{i}_correct",

            "value":
            digit_stats[i]["correct"]
        })

        final_results.append({
            "category":
            f"digit_{i}_wrong",

            "value":
            digit_stats[i]["wrong"]
        })

    result_df = pd.DataFrame(
        final_results
    )

    result_df.to_csv(
        RESULT_FILE,
        index=False
    )

    print()
    print(
        "========== 최종 결과 =========="
    )

    print(
        f"MNIST 정확도: "
        f"{mnist_accuracy*100:.2f}%"
    )

    print(
        f"손글씨 정확도: "
        f"{(total_correct/total_samples)*100:.2f}%"
    )

    print(
        f"맞힌 개수: "
        f"{total_correct}"
    )

    print(
        f"틀린 개수: "
        f"{total_samples-total_correct}"
    )

    print(
        f"결과 저장 파일: "
        f"{RESULT_FILE}"
    )

else:

    print(
        "테스트할 png 파일이 없습니다."
    )