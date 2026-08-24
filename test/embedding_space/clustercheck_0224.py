import os
import sys
import re
import random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from tqdm import tqdm

# ==============================================================================
# 0. 환경 경로 자동 수정 (Import 오류 해결)
# ==============================================================================
current_file_path = Path(__file__).resolve()
project_root = None

# 위로 단계적으로 올라가며 'src' 폴더가 있는 프로젝트 루트를 찾기
for parent in current_file_path.parents:
    if (parent / "src").exists():
        project_root = parent
        break

if project_root is None:
    # 예비 처리: test/embedding_space/ 아래에 있다고 가정하고 상위 3단계 사용
    project_root = current_file_path.parent.parent.parent

if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

print(f"📂 [Path] 프로젝트 루트 인식됨: {project_root}")

try:
    # 학습 시 구조와 100% 동일하도록 소스에서 강제 import
    from src.models.Mapping_network import LipAE, AudioProjector
    print("✅ [Import] src에서 모델 정의 import 성공")
except ImportError as e:
    print(f"❌ [Error] import 실패. {project_root}/src/models/Mapping_network.py 존재 여부 확인 필요")
    print(f"상세 오류: {e}")
    sys.exit(1)

# ==============================================================================
# 1. 설정 및 경로
# ==============================================================================
class EvalConfig:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 가중치 경로
    JOINT_CKPT = Path("/home/ser/Wav2vec2.0/checkpoints/collab_v8_global/checkpoint_e400.pth") 
    
    # 데이터 경로
    IMG_ROOT = Path("/home/ser/Wav2vec2.0/data/processed/Image")
    AUD_ROOT = Path("/home/ser/Wav2vec2.0/data/processed/features")
    LABEL_DICT = Path("/home/ser/Wav2vec2.0/contrastive_pair/final_all_labels.npy")
    
    # 샘플링 및 출력
    SAMPLE_SIZE = 30000  # 먼저 2000 정도로 테스트해서 유사도 정상 여부 확인 권장
    OUTPUT_IMG = "collab_v8_global_e400.png"

# ==============================================================================
# 2. 가중치 로딩 진단 도구
# ==============================================================================
def diagnostic_load(model, state_dict, name="Model"):
    """
    단순 strict=False 대신, 로딩 실패한 레이어를 추적
    """
    if not state_dict:
        print(f"⚠️ [Warning] {name} 가중치 딕셔너리가 비어 있음. checkpoint 내용 확인 필요")
        return

    # DataParallel로 생긴 'module.' prefix 제거
    first_key = next(iter(state_dict.keys()))
    if first_key.startswith("module."):
        state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}

    info = model.load_state_dict(state_dict, strict=False)
    
    # Decoder 관련 누락은 평가에서 정상 (재구성 branch 불필요)
    real_missing = [k for k in info.missing_keys if "decoder" not in k.lower()]
    
    if real_missing:
        print(f"❌ [Critical] {name} 핵심 가중치 레이어 누락 (랜덤 초기화 가능성 있음!):")
        for k in real_missing[:3]: print(f"   - {k}")
    else:
        print(f"✅ [Success] {name} 핵심 가중치 정상 로딩")

# ==============================================================================
# 3. 메인 실행 로직
# ==============================================================================
def run_evaluation():
    cfg = EvalConfig()
    print(f"\n--- [1/5] 모델 및 가중치 로딩 진단 ---")

    vis_model = LipAE(768).to(cfg.device)
    aud_projector = AudioProjector(768).to(cfg.device)
    
    if not cfg.JOINT_CKPT.exists():
        print(f"❌ [Error] 가중치 파일을 찾을 수 없음: {cfg.JOINT_CKPT}")
        return

    ckpt = torch.load(cfg.JOINT_CKPT, map_location=cfg.device)
    
    # 다양한 저장 형식 자동 인식
    vis_state = ckpt.get('vis', ckpt.get('vis_state_dict', {}))
    aud_state = ckpt.get('aud', ckpt.get('aud_state_dict', {}))
    
    diagnostic_load(vis_model, vis_state, "Visual_Encoder")
    diagnostic_load(aud_projector, aud_state, "Audio_Projector")
    
    vis_model.eval()
    aud_projector.eval()

    # 라벨 데이터 로딩
    if not cfg.LABEL_DICT.exists():
        print(f"❌ [Error] 라벨 파일 누락: {cfg.LABEL_DICT}")
        return
    data_dict = np.load(cfg.LABEL_DICT, allow_pickle=True).item()
    all_keys = list(data_dict.keys())
    selected_keys = random.sample(all_keys, min(len(all_keys), cfg.SAMPLE_SIZE))

    # 오디오 인덱스 스캔
    audio_map = {f.name: f for f in cfg.AUD_ROOT.rglob("*.npy")}

    # 특징 추출
    z_v_all, z_a_all, colors = [], [], []
    v_transform = transforms.Compose([transforms.Resize((96, 96)), transforms.ToTensor()])

    print(f"--- [2/5] 특징 추출 및 정량 분석 ---")
    success_count = 0
    total_sim = 0.0
    
    for file_key in tqdm(selected_keys):
        # Video ID와 프레임 번호 파싱
        match = re.search(r'(P\d+_\d+).*?f(\d+)', file_key)
        if not match: continue
        
        video_id, frame_idx = match.group(1), match.group(2)
        subject_id = video_id.split('_')[0]
        
        img_path = cfg.IMG_ROOT / f"{subject_id}_roi" / f"{video_id}_f{frame_idx}.jpg"
        if not img_path.exists():
            img_path = cfg.IMG_ROOT / f"{subject_id}_roi" / f"{video_id}_fx{frame_idx}.jpg"
        
        aud_found = audio_map.get(f"{video_id}.npy") or audio_map.get(f"{video_id}_c.npy")
        
        if img_path.exists() and aud_found:
            try:
                with torch.no_grad():
                    # 학습 스크립트 반환 형식 (z_v, recon) 처리
                    img_t = v_transform(Image.open(img_path).convert("RGB")).unsqueeze(0).to(cfg.device)
                    outputs = vis_model(img_t)
                    zv_raw = outputs[0] if isinstance(outputs, (tuple, list)) else outputs
                    zv = F.normalize(zv_raw, dim=-1)
                    
                    # 오디오 특징 처리
                    aud_feat = np.load(aud_found).astype(np.float32)
                    pos = int(int(frame_idx) * 5.0 / 3.0) # 30fps -> 50fps 매핑
                    pos = min(pos, len(aud_feat) - 1)
                    
                    a_vec = torch.from_numpy(aud_feat[pos]).float().unsqueeze(0).to(cfg.device)
                    za = F.normalize(aud_projector(a_vec), dim=-1)
                    
                    # 코사인 유사도 계산
                    sim = (zv * za).sum().item()
                    total_sim += sim
                    
                    z_v_all.append(zv.cpu().numpy().flatten())
                    z_a_all.append(za.cpu().numpy().flatten())
                    colors.append(data_dict[file_key])
                    success_count += 1
            except Exception: continue
    
    if success_count < 10:
        print("❌ 특징 추출 실패. 데이터 경로 확인 필요")
        return

    avg_sim = total_sim / success_count
    print(f"📊 추출 완료! 샘플 수: {success_count} | 평균 코사인 유사도 (AV 정렬): {avg_sim:.4f}")

    # 4. t-SNE 차원 축소
    print(f"--- [3/5] t-SNE 실행 중 ({success_count*2}개 포인트 처리) ---")
    combined = np.vstack([z_a_all, z_v_all])
    tsne = TSNE(n_components=2, perplexity=min(30, success_count-1), random_state=42, init='pca')
    res_2d = tsne.fit_transform(combined)
    z_a_2d, z_v_2d = res_2d[:success_count], res_2d[success_count:]

    # 5. 시각화 렌더링
    print("--- [4/5] 진단 그래프 생성 중... ---")
    plt.figure(figsize=(12, 10))
    # AV 연결선 표시
    for i in range(min(success_count, 100)):
        plt.plot([z_a_2d[i, 0], z_v_2d[i, 0]], [z_a_2d[i, 1], z_v_2d[i, 1]], color="gray", alpha=0.15, lw=0.5)

    sc_v = plt.scatter(z_v_2d[:, 0], z_v_2d[:, 1], c=colors, cmap='jet', marker="x", s=25, alpha=0.7, label="Visual (x)")
    sc_a = plt.scatter(z_a_2d[:, 0], z_a_2d[:, 1], c=colors, cmap='jet', marker="o", s=35, alpha=0.4, label="Audio (o)")

    plt.title(f"Diagnostic Alignment (Avg Sim: {avg_sim:.4f})\nCheckpoint: {cfg.JOINT_CKPT.name}")
    plt.colorbar(sc_v, label="Cluster ID")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.savefig(cfg.OUTPUT_IMG, dpi=300)
    print(f"✨ [완료] 결과 이미지 저장됨: {os.path.abspath(cfg.OUTPUT_IMG)}")

if __name__ == "__main__":
    run_evaluation()