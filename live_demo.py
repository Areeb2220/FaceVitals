import os
import cv2
import numpy as np
import time
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

try:
    import torch
    from step3_train import get_model
    TORCH_OK = True
except ImportError:
    TORCH_OK = False

from step2_preprocess import FaceROI, normalize_skin_tone, classify_fitzpatrick
from step4_inference import estimate_vitals

def main():
    print("\n==================================================")
    print(" MMC FaceVitals™ — Live Webcam Scanner")
    print("==================================================")
    
    # Load model
    model_name = "PhysMamba"
    device = "cpu"
    model = None
    if TORCH_OK:
        device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
        model = get_model(model_name)
        ckpt_path = Path(__file__).parent / "checkpoints" / f"{model_name.lower()}_best.pth"
        if ckpt_path.exists():
            model.load_state_dict(torch.load(ckpt_path, map_location=device))
            print(f"✓ Loaded trained {model_name} model on {device}")
        else:
            print("[WARN] Trained weights not found. Running with initial weights.")
        model.to(device).eval()
    
    # Open default webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Could not open webcam.")
        return
        
    roi = FaceROI()
    frames_raw = []
    fitz_votes = []
    
    print("\nStarting camera window... Look straight at the camera and stay steady.")
    print("Press 'q' to quit.")
    
    vitals_text = "Analyzing... Keep steady"
    last_update = time.time()
    
    while True:
        ok, frame = cap.read()
        if not ok: break
        
        # Mirror frame
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        
        # Detect face ROI
        bbox = roi.get_bbox(frame)
        if bbox is not None:
            x, y, fw, fh = bbox
            # Draw box around face
            cv2.rectangle(frame, (x, y), (x+fw, y+fh), (0, 255, 0), 2)
            
            # Crop face
            face = frame[y:y+fh, x:x+fw]
            if face.size > 0:
                face_resized = cv2.resize(face, (128, 128))
                
                # Classify skin tone initially
                if len(frames_raw) < 10:
                    mask = np.ones((128, 128), dtype=np.uint8) * 255
                    fitz_votes.append(classify_fitzpatrick(face_resized, mask))
                    
                frames_raw.append(face_resized)
                
                # Keep sliding window of last 150 frames (~5 seconds of data)
                if len(frames_raw) > 150:
                    frames_raw.pop(0)
        
        # Process and update vitals every 2 seconds
        if len(frames_raw) >= 128 and (time.time() - last_update > 2.0):
            last_update = time.time()
            fitzpatrick = int(np.round(np.mean(fitz_votes))) if fitz_votes else 3
            
            # Normalize
            frames_arr = np.stack(frames_raw).astype(np.float32) / 255.0
            frames_norm = normalize_skin_tone(frames_arr, fitzpatrick)
            
            # Run model
            x_input = np.transpose(frames_norm, (3, 0, 1, 2))
            x_input = np.expand_dims(x_input, axis=0)
            
            if TORCH_OK and model is not None:
                with torch.no_grad():
                    x_tensor = torch.from_numpy(x_input).to(device)
                    pred = model(x_tensor).cpu().numpy()[0]
            else:
                # Fallback POS
                pos_sig = np.array([np.mean(f, axis=(0, 1)) for f in frames_raw])
                pred = pos_sig[:, 1] - pos_sig[:, 2] # G - R
                
            vitals = estimate_vitals(pred, fps=30.0)
            vitals_text = f"HR: {vitals['heart_rate_bpm']} BPM | RR: {vitals['respiration_rate_rpm']} RPM | BP: {vitals['blood_pressure']} | Skin: Type {fitzpatrick}"
            print(f"\r[Vitals] {vitals_text}", end="")
            
        # Draw UI overlay on the window
        cv2.putText(frame, "MMC FaceVitals(TM)", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(frame, vitals_text, (20, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        cv2.imshow("MMC FaceVitals Scanner", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()
    print("\nScan stopped.")

if __name__ == "__main__":
    main()
