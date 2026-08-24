import numpy as np
import urllib.request

def generate():
    # 按照你 CSV 表头显示的从小到大的 40 个索引顺序
    indices = [0, 13, 14, 17, 37, 39, 40, 61, 78, 80, 81, 82, 84, 87, 88, 91, 95, 146, 178, 181, 185, 191, 267, 269, 270, 291, 308, 310, 311, 312, 314, 317, 318, 321, 324, 375, 402, 405, 409, 415]
    
    url = "https://raw.githubusercontent.com/google/mediapipe/master/mediapipe/modules/face_geometry/data/canonical_face_model.obj"
    response = urllib.request.urlopen(url)
    content = response.read().decode('utf-8')
    vertices = []
    for line in content.split('\n'):
        if line.startswith('v '):
            p = line.split()
            vertices.append([float(p[1]), float(p[2]), float(p[3])])
    
    all_468 = np.array(vertices)
    template = all_468[indices].copy()
    template -= np.mean(template, axis=0) # 中心化
    template[:, 1] *= -1 # 锁定 Y 朝下
    np.save("standard_face_40.npy", template)
    print("模板 standard_face_40.npy 已生成。")

if __name__ == "__main__":
    generate()