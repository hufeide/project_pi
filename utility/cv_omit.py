import cv2
import numpy as np

def is_blank_composition(img, debug=False):
    # img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    # 1) 自适应二值化
    img = np.array(img.convert('L'), dtype=np.uint8) # 'L' 表示灰度
    # 如果需要保证 dtype 是 uint8
    # img = img_gray.astype(np.uint8)
    binary = cv2.adaptiveThreshold(
        img, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY_INV, 25, 10
    )

    # 2) 分别提取横线和竖线（网格骨架）
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 40))

    horizontal_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horizontal_kernel)
    vertical_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, vertical_kernel)

    grid = cv2.add(horizontal_lines, vertical_lines)

    # 3) 去掉网格：文本 = 二值化 - 网格
    text_layer = cv2.subtract(binary, grid)

    # 4) 去噪：文字笔画是连通区域，网格残余会非常细
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3,3))
    text_layer = cv2.morphologyEx(text_layer, cv2.MORPH_OPEN, kernel)

    # 5) 统计剩余像素占比
    white_pixels = np.sum(text_layer > 0)
    total_pixels = text_layer.size
    ratio = white_pixels / total_pixels

    if debug:
        cv2.imwrite("binary.png", binary)
        cv2.imwrite("grid.png", grid)
        cv2.imwrite("text_layer.png", text_layer)
        print("文字像素占比:", ratio)

    # 该阈值非常稳定：0.0005 以下基本是纯空白网格
    return 1-int(ratio < 0.0005)


# 调用
if __name__ == "__main__":
    blank = is_blank_composition("/data/weidu_new/code_25/0703/dfjg_chinese_rec_v1/Template/temp_hu/37002000170061_00_2_13.png", debug=True)
    print("是否为空白作文：", blank)
