import os
import sys
import json
import numpy as np
from pathlib import Path

# PROJECT PATHS
PROJECT_ROOT = Path(__file__).parent
DATA_DIR     = PROJECT_ROOT / "data"
LOG_FILE     = PROJECT_ROOT / "dataset_status.json"

DATASETS = {
    "UBFC-rPPG": {
        "path":        DATA_DIR / "UBFC-rPPG",
        "request_url": "https://sites.google.com/view/ybenezeth/ubfcrppg",
        "subjects":    42,
        "fps":         30,
        "skin_tones":  "Fitzpatrick I-III",
    },
    "PURE": {
        "path":        DATA_DIR / "PURE",
        "request_url": "https://www.tu-ilmenau.de/neurob/data-sets-code/pulse-rate",
        "subjects":    10,
        "fps":         30,
        "skin_tones":  "Fitzpatrick I-II",
    },
    "MMPD": {
        "path":        DATA_DIR / "MMPD",
        "request_url": "https://github.com/McJackTang/MMPD_rPPG_dataset",
        "subjects":    33,
        "fps":         30,
        "skin_tones":  "Fitzpatrick III-VI (Pakistani skin tones included)",
    }
}

def validate_ubfc(path: Path) -> dict:
    if not path.exists():
        return {"valid": False, "subjects": 0, "reason": "Directory not found"}
    subjects = [d for d in path.iterdir() if d.is_dir() and d.name.startswith("subject")]
    ok = len(subjects) >= 5
    return {"valid": ok, "subjects": len(subjects), "reason": "OK" if ok else "Too few subjects"}

def validate_pure(path: Path) -> dict:
    if not path.exists():
        return {"valid": False, "subjects": 0, "reason": "Directory not found"}
    sessions = [d for d in path.iterdir() if d.is_dir()]
    ok = len(sessions) >= 5
    return {"valid": ok, "subjects": len(sessions), "reason": "OK" if ok else "Too few sessions"}

def validate_mmpd(path: Path) -> dict:
    if not path.exists():
        return {"valid": False, "subjects": 0, "reason": "Directory not found"}
    subjects = [d for d in path.iterdir() if d.is_dir() and d.name.startswith("subject")]
    ok = len(subjects) >= 5
    return {"valid": ok, "subjects": len(subjects), "reason": "OK" if ok else "Too few subjects"}

VALIDATORS = {
    "UBFC-rPPG": validate_ubfc,
    "PURE":      validate_pure,
    "MMPD":      validate_mmpd,
}

def create_synthetic_ubfc(path: Path, n_subjects: int = 5):
    import cv2
    path.mkdir(parents=True, exist_ok=True)
    FPS, DUR, W, H = 30, 10, 128, 128
    print(f"Creating {n_subjects} synthetic UBFC subjects...")
    for s in range(1, n_subjects + 1):
        subj = path / f"subject{s:02d}"
        subj.mkdir(exist_ok=True)
        t = np.linspace(0, DUR, FPS * DUR)
        hr = 60 + s * 5
        ppg = np.sin(2 * np.pi * hr / 60 * t) + 0.05 * np.random.randn(len(t))
        with open(subj / "ground_truth.txt", "w") as f:
            for i in range(len(t)):
                f.write(f"{ppg[i]:.6f}\t{hr:.2f}\t{t[i]:.4f}\n")
        vid_path = str(subj / "vid.avi")
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        writer = cv2.VideoWriter(vid_path, fourcc, FPS, (W, H))
        for i in range(FPS * DUR):
            r = int(180 + 20 * np.sin(2 * np.pi * hr / 60 * i / FPS))
            g = int(120 + 15 * ppg[i])
            b = 100
            frame = np.full((H, W, 3), [b, g, r], dtype=np.uint8)
            cv2.ellipse(frame, (W//2, H//2), (W//3, H//2-5), 0, 0, 360, (b, g, r), -1)
            writer.write(frame)
        writer.release()
    print("✓ Synthetic UBFC created.")

def create_synthetic_pure(path: Path, n_sessions: int = 5):
    import cv2
    path.mkdir(parents=True, exist_ok=True)
    FPS, DUR = 30, 10
    print(f"Creating {n_sessions} synthetic PURE sessions...")
    for s in range(1, n_sessions + 1):
        sess_name = f"{s:02d}-01"
        sess_dir = path / sess_name / sess_name
        sess_dir.mkdir(parents=True, exist_ok=True)
        hr = 65 + s * 4
        t = np.linspace(0, DUR, FPS * DUR)
        ppg = np.sin(2 * np.pi * hr / 60 * t).tolist()
        for i in range(FPS * DUR):
            frame = np.zeros((128, 128, 3), dtype=np.uint8)
            r = int(160 + 20 * np.sin(2 * np.pi * hr / 60 * i / FPS))
            cv2.ellipse(frame, (64, 64), (40, 50), 0, 0, 360, (90, 120, r), -1)
            cv2.imwrite(str(sess_dir / f"{i:05d}.png"), frame)
        gt = {
            "Name": sess_name,
            "/FullPackage": [
                {"Value": {"pulseRate": hr, "waveform": v}, "Timestamp": i * (1000 / FPS)}
                for i, v in enumerate(ppg)
            ]
        }
        with open(path / sess_name / f"{sess_name}.json", "w") as f:
            json.dump(gt, f)
    print("✓ Synthetic PURE created.")

def create_synthetic_mmpd(path: Path, n_subjects: int = 5):
    from scipy.io import savemat
    path.mkdir(parents=True, exist_ok=True)
    FPS, FRAMES = 30, 300
    print(f"Creating {n_subjects} synthetic MMPD subjects (dark skin simulation)...")
    SKIN_TONES = {3: (90, 110, 150), 4: (70, 90, 120), 5: (50, 70, 95), 6: (30, 50, 70)}
    for s in range(1, n_subjects + 1):
        subj_dir = path / f"subject{s}"
        subj_dir.mkdir(exist_ok=True)
        skin_type = list(SKIN_TONES.keys())[s % 4]
        bgr = SKIN_TONES[skin_type]
        for sess in range(5):
            hr = 60 + s * 5 + sess * 2
            t = np.linspace(0, FRAMES / FPS, FRAMES)
            ppg = np.sin(2 * np.pi * hr / 60 * t) + 0.05 * np.random.randn(len(t))
            frames = np.zeros((128, 128, 3, FRAMES), dtype=np.uint8)
            for i in range(FRAMES):
                r_val = int(bgr[2] + 8 * ppg[i])
                frames[:, :, 0, i] = bgr[0]
                frames[:, :, 1, i] = bgr[1]
                frames[:, :, 2, i] = np.clip(r_val, 0, 255)
            mat_data = {
                "video":       frames,
                "GT_ppg":      ppg.reshape(1, -1),
                "HR_bpm":      np.array([[float(hr)]]),
                "FS":          np.array([[float(FPS)]]),
                "skin_color":  np.array([[skin_type]]),
                "motion":      np.array([[1]]),
                "light":       np.array([[1]]),
            }
            savemat(subj_dir / f"p{s}_{sess}.mat", mat_data)
    print("✓ Synthetic MMPD created.")

def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print("\n==================================================")
    print(" MMC rPPG — Dataset Status Check")
    print("==================================================")
    status = {}
    all_ready = True
    for name, info in DATASETS.items():
        res = VALIDATORS[name](info["path"])
        status[name] = res
        icon = "✓" if res["valid"] else "✗"
        print(f" [{icon}] {name} (Skin: {info['skin_tones']}) -> {res['reason']}")
        if not res["valid"]:
            all_ready = False
    
    with open(LOG_FILE, "w") as f:
        json.dump(status, f, indent=2, default=str)

    if not all_ready:
        print("\nReal datasets not found. Generating synthetic datasets for testing...")
        try:
            create_synthetic_ubfc(DATA_DIR / "UBFC-rPPG")
            create_synthetic_pure(DATA_DIR / "PURE")
            create_synthetic_mmpd(DATA_DIR / "MMPD")
            print("✓ Synthetic datasets created successfully. Ready for step 2.")
        except Exception as e:
            print(f"[ERROR] Failed to create synthetic data: {e}")
    else:
        print("\n✓ Real datasets found! Ready for step 2.")

if __name__ == "__main__":
    main()
