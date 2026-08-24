import os
from pathlib import Path

def sync_landmarks_and_npy(img_root, npy_root, dry_run=False):
    """
    遍历 npy 文件夹，如果对应的图片文件夹里没有对应的图片，则删除 npy。
    """
    img_root = Path(img_root).resolve()  # 使用绝对路径，防止出错
    npy_root = Path(npy_root).resolve()
    
    # 常见的图片后缀，防止因为大小写或格式导致误删
    image_extensions = ['.jpg', '.jpeg', '.png', '.JPG', '.PNG']
    
    # 获取所有的 .npy 文件
    all_npy_files = list(npy_root.rglob("*.npy"))
    print(f"🔍 检查开始: 在 {npy_root} 下找到 {len(all_npy_files)} 个 .npy 文件")
    
    deleted_count = 0
    kept_count = 0

    for npy_path in all_npy_files:
        # 1. 核心：计算相对于根目录的路径 (例如: P3_75/crop_f36_p1_mask.npy)
        # 这确保了子文件夹层级 (P3_75) 被包含在内
        rel_path = npy_path.relative_to(npy_root)
        
        # 2. 检查该相对路径下，图片是否存在（尝试多种后缀）
        img_exists = False
        for ext in image_extensions:
            # 构造图片预期路径 (例如: landmarks/P3_75/crop_f36_p1_mask.jpg)
            target_img_path = img_root / rel_path.with_suffix(ext)
            if target_img_path.exists():
                img_exists = True
                break
        
        if img_exists:
            kept_count += 1
        else:
            deleted_count += 1
            if deleted_count <= 5: # 只打印前 5 个作为样例，防止刷屏
                print(f"❌ 找不到图片，对应的 NPY 将被清理:")
                print(f"   NPY 路径: {npy_path}")
                print(f"   曾尝试在图片目录寻找: {img_root / rel_path.with_suffix('.jpg')}")
            
            if not dry_run:
                try:
                    os.remove(npy_path)
                except Exception as e:
                    print(f"   删除出错: {e}")

    print("-" * 50)
    print(f"📊 检查完成:")
    print(f"   - 保留 (匹配成功): {kept_count} 个")
    print(f"   - 清理 (无匹配图): {deleted_count} 个")
    
    if dry_run:
        print("\n💡 提示: 当前为预览模式。确认路径输出无误后，将 dry_run 改为 False 执行删除。")

if __name__ == "__main__":
    # 请务必在此确认路径是否正确
    IMAGE_DIR = "landmarks"
    NPY_DIR = "landmarks_npy"
    
    sync_landmarks_and_npy(IMAGE_DIR, NPY_DIR, dry_run=False)