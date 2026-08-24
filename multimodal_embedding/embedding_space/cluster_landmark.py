import os
import glob
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm
from PIL import Image
import hdbscan
import umap
from sklearn.decomposition import PCA

# ==========================================
# Config
# ==========================================
class Config:
    # 데이터 경로 (이미지와 npy가 같은 폴더 혹은 대응되는 구조라고 가정)
    img_root = "data/processed/image_landmarks"
    npy_root = "data/processed/landmarks" # npy 파일 경로 (없으면 img_root와 동일하게)
    
    # 클러스터링 설정
    min_cluster_size = 15
    min_samples = 5
    
    # 시각화 설정
    plot_limit = 5000 # 산점도 그릴 최대 포인트 수

# ==========================================
# 1. Landmark Normalization (The "Secret Sauce")
# ==========================================
def normalize_shape(landmarks):
    """
    입 모양(40, 2)을 위치와 크기에 불변하도록 정규화합니다.
    (Generalized Procrustes Analysis의 간소화 버전)
    """
    # 1. 입력이 (80,) 형태면 (40, 2)로 변환
    if landmarks.ndim == 1:
        landmarks = landmarks.reshape(-1, 2)
        
    # 2. 중심점 이동 (Translation Invariance)
    # 모든 점의 평균을 구해서 0,0으로 이동
    centroid = np.mean(landmarks, axis=0)
    centered = landmarks - centroid
    
    # 3. 크기 정규화 (Scale Invariance)
    # 중심으로부터의 평균 거리(RMS)로 나눔 -> 모든 입술의 크기가 1.0 근처가 됨
    scale = np.sqrt(np.sum(centered**2) / len(centered))
    if scale < 1e-6: scale = 1.0 # 0 나누기 방지
    normalized = centered / scale
    
    # 4. 회전 보정 (Optional)
    # 만약 얼굴이 기울어진 영상이 많다면 양 입꼬리 각도를 계산해 회전시켜야 함.
    # 일단은 Translation + Scale Normalization만으로도 훨씬 좋아짐.
    
    return normalized.flatten() # 다시 1차원 벡터로 (80,)

# ==========================================
# 2. Data Loading
# ==========================================
def load_data(img_dir, npy_dir):
    print("Loading data...")
    img_paths = sorted(list(Path(img_dir).rglob("*.jpg"))) + sorted(list(Path(img_dir).rglob("*.png")))
    
    data_vectors = []
    valid_img_paths = []
    
    for img_p in tqdm(img_paths):
        # print(img_p)
        # 이미지 이름에 대응하는 npy 찾기
        # 예: frame_001.jpg -> frame_001.npy
        # npy_p = Path(npy_dir) / img_p.with_suffix('.npy').name
        # print(npy_p)
        
        # 만약 폴더 구조가 같다면:
        npy_p = Path(str(img_p).replace("image_landmarks", "landmarks")).with_suffix('.npy')
        # npy_p=npy_p.replace("image_landmarks","landmarks")
        # print(npy_p)
        
        if not npy_p.exists():
            continue
            
        try:
            # Load Landmark
            lm = np.load(npy_p)
            
            # (40, 2) or (80,) 체크
            if lm.size != 80 and lm.shape != (40, 2):
                continue
                
            # 정규화 수행
            norm_vec = normalize_shape(lm)
            
            data_vectors.append(norm_vec)
            valid_img_paths.append(img_p)
            
        except Exception as e:
            print(f"Error loading {npy_p}: {e}")
            continue
            
    return np.array(data_vectors), valid_img_paths

# ==========================================
# 3. Main Process
# ==========================================
def main():
    # 1. 데이터 로드
    # npy_root가 따로 없다면 img_root를 그대로 사용
    X, paths = load_data(Config.img_root, Config.npy_root if os.path.exists(Config.npy_root) else Config.img_root)
    
    if len(X) == 0:
        print("데이터를 찾을 수 없습니다. 경로를 확인하세요.")
        return

    print(f"Loaded {len(X)} samples. Shape: {X.shape}")

    # 2. 차원 축소 (Visualization용)
    print("Running UMAP...")
    reducer = umap.UMAP(n_neighbors=30, min_dist=0.0, n_components=2, metric='euclidean')
    embedding = reducer.fit_transform(X)

    # 3. 클러스터링 (HDBSCAN)
    # metric='euclidean' 사용 (좌표 거리 자체가 모양의 유사도임)
    print("Running HDBSCAN...")
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=Config.min_cluster_size,
        min_samples=Config.min_samples,
        metric='euclidean' 
    )
    labels = clusterer.fit_predict(X) # 원본(정규화된 좌표)을 넣는 것이 보통 더 정확함
    
    num_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    print(f"Found {num_clusters} clusters (Noise ratio: {np.sum(labels==-1)/len(labels):.2f})")

    # 4. 결과 시각화
    plt.figure(figsize=(14, 10))
    
    # 산점도
    scatter = plt.scatter(embedding[:, 0], embedding[:, 1], c=labels, cmap='tab20', s=5, alpha=0.6)
    plt.colorbar(scatter, label='Cluster ID')
    plt.title(f"Mouth Shape Clusters (Based on {X.shape[1]//2} Landmarks)")
    
    # 각 클러스터의 "평균 입 모양" 그리기 (매우 유용함)
    unique_labels = sorted(list(set(labels)))
    if -1 in unique_labels: unique_labels.remove(-1) # 노이즈 제외
    
    # 시각화를 위해 UMAP 공간상에 대표 입모양 오버레이 (옵션)
    # 여기서는 별도 그리드로 평균 모양을 시각화합니다.
    
    plt.tight_layout()
    plt.savefig("cluster_scatter.png")
    plt.close()

    # 5. 클러스터별 "평균 모양(Skeleton)"과 "대표 이미지" 저장
    print("Exporting cluster visualizations...")
    os.makedirs("cluster_viz", exist_ok=True)
    
    for lbl in unique_labels:
        # 해당 클러스터의 데이터 인덱스
        idxs = np.where(labels == lbl)[0]
        
        # 1) 평균 랜드마크 계산 (Mean Shape)
        cluster_vectors = X[idxs]
        mean_shape = cluster_vectors.mean(axis=0).reshape(-1, 2)
        
        # 2) 랜드마크 시각화
        fig, ax = plt.subplots(1, 2, figsize=(10, 5))
        
        # 왼쪽: 평균 랜드마크 (점을 연결하지 않고 산점도로 표현)
        ax[0].scatter(mean_shape[:, 0], -mean_shape[:, 1], c='red', s=20) # y축 반전 (이미지 좌표계)
        ax[0].set_title(f"Cluster {lbl}: Mean Shape ({len(idxs)} samples)")
        ax[0].set_aspect('equal')
        ax[0].axis('off')
        
        # 오른쪽: 실제 샘플 이미지 4장 
        sample_idxs = np.random.choice(idxs, min(4, len(idxs)), replace=False)
        
        # 4장 합치기 (2x2 grid)
        sample_imgs = []
        for s_idx in sample_idxs:
            try:
                img = Image.open(paths[s_idx]).convert('RGB').resize((100, 100))
                sample_imgs.append(np.array(img))
            except: pass
            
        if sample_imgs:
            # 간단하게 가로로 붙임
            collage = np.hstack(sample_imgs)
            ax[1].imshow(collage)
            ax[1].set_title("Sample Images")
            ax[1].axis('off')
            
        plt.savefig(f"cluster_viz/cluster_{lbl:02d}.png")
        plt.close()

    print("Done! Check 'cluster_scatter.png' and 'cluster_viz' folder.")

if __name__ == "__main__":
    main()