import re
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

class Stage2Dataset(Dataset):
    def __init__(self, cfg):
        self.cfg = cfg
        data_dict = np.load(cfg.label_dict_path, allow_pickle=True).item()
        self.audio_map = {f.stem.lower(): f for f in cfg.aud_root.rglob("*.npy")}
        self.data_items = []
        self.coord_cache = {} 

        # 🌟 修复 Python 3.10 下 f-string 不能包含反斜杠的问题
        unique_vids = set()
        for k in data_dict.keys():
            m = re.search(r'P(\d+_\d+)', k)
            if m:
                unique_vids.add("P" + m.group(1))

        print(f"📦 正在缓存 {len(unique_vids)} 个视频的坐标数据...")
        for vid in tqdm(unique_vids, leave=False):
            sid = vid.split('_')[0]
            c_dir = cfg.mask_coord_root / f"{sid}_roi" / vid
            if not c_dir.exists(): c_dir = cfg.mask_coord_root / vid
            meta_p, npy_p = c_dir / "meta.csv", c_dir / "lip_rois.npy"
            if meta_p.exists() and npy_p.exists():
                self.coord_cache[vid] = {"df": pd.read_csv(meta_p), "rois": np.load(npy_p)}

        for fk in tqdm(data_dict.keys(), desc="Aligning Data"):
            v_m, f_m = re.search(r'P(\d+_\d+)', fk), re.search(r'f(\d+)', fk)
            if not v_m or not f_m: continue
            vid, fid = "P" + v_m.group(1), f_m.group(1)
            o_path = cfg.masked_root / vid / "original" / f"crop_f{fid}_p1_mask.jpg"
            aud_path = self.audio_map.get(vid.lower()) or self.audio_map.get(f"{vid.lower()}_c")
            
            if o_path.exists() and aud_path and vid in self.coord_cache:
                df = self.coord_cache[vid]["df"]
                pattern = rf"^crop_f{fid}_p\d+(?:_mask)?\.jpg$"
                matches = df[df['filename'].str.contains(pattern, regex=True, na=False)]
                if not matches.empty:
                    self.data_items.append({"o": o_path, "vid": vid, "row_idx": matches.index[0], "aud": aud_path, "fid": int(fid)})

        self.tf = transforms.Compose([transforms.Resize((96, 96)), transforms.ToTensor()])

    def _get_interpolated_audio(self, audio_feat, fx):
        pos = fx * 5.0 / 3.0
        idx_low = int(np.floor(pos))
        idx_high = int(np.ceil(pos))
        alpha = pos - idx_low
        T = audio_feat.shape[0]
        idx_low = min(idx_low, T - 1)
        idx_high = min(idx_high, T - 1)
        return (1 - alpha) * audio_feat[idx_low] + alpha * audio_feat[idx_high]

    def __len__(self): return len(self.data_items)

    def __getitem__(self, idx):
        item = self.data_items[idx]
        img_o = Image.open(item["o"]).convert("RGB")
        W, H = img_o.size
        roi_box = self.coord_cache[item["vid"]]["rois"][item["row_idx"]]
        x, y, w, h = map(int, roi_box)
        
        img_m_np = np.array(img_o).copy()
        img_m_np[y:y+h, x:x+w, :] = 0
        img_roi = img_o.crop((x, y, x + w, y + h))
        
        box_norm = torch.tensor([x/W, y/H, (x+w)/W, (y+h)/H])
        full_aud = np.load(item["aud"]).astype(np.float32)
        aud_vec = self._get_interpolated_audio(full_aud, item["fid"])
        
        return {
            "m": self.tf(Image.fromarray(img_m_np)), "o": self.tf(img_o), 
            "roi": self.tf(img_roi), "aud": torch.from_numpy(aud_vec), 
            "box_n": box_norm, "raw_aud": str(item["aud"]), "vid": item["vid"]
        }