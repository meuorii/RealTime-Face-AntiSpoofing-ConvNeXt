import cv2, time, torch, torch.nn.functional as F
from torchvision import models, transforms
from insightface.app import FaceAnalysis
from utils.camera_stream import CameraStream
from PIL import Image
import numpy as np

torch.backends.cudnn.benchmark = True
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load ConvNeXt model
MODEL_PATH = "models/convnext_tiny_best.pth"
model = models.convnext_tiny(pretrained=False)
model.classifier[2] = torch.nn.Linear(model.classifier[2].in_features, 2)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval().to(device)

# RetinaFace setup
face_app = FaceAnalysis(name="buffalo_l")
face_app.prepare(ctx_id=0 if torch.cuda.is_available() else -1)

tfm = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

def predict_face(face_bgr):
    rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    tensor = tfm(Image.fromarray(rgb)).unsqueeze(0).to(device)
    with torch.no_grad():
        p = F.softmax(model(tensor), dim=1)[0].cpu().numpy()
    label = "REAL ✅" if p[1] > p[0] else "FAKE 🚫"
    return label, p[1] if p[1] > p[0] else p[0]

stream = CameraStream(0)
fps, count, t0 = 0, 0, time.time()

try:
    while True:
        frame = stream.read()
        if frame is None:
            continue
        h, w, _ = frame.shape
        faces = face_app.get(frame)
        for f in faces:
            x1, y1, x2, y2 = map(int, f.bbox)
            x1, y1 = max(0,x1), max(0,y1)
            x2, y2 = min(w,x2), min(h,y2)
            if y2<=y1 or x2<=x1: continue
            crop = frame[y1:y2,x1:x2]
            label, conf = predict_face(crop)
            color = (0,255,0) if "REAL" in label else (0,0,255)
            cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)
            cv2.putText(frame,f"{label} {conf:.2f}",(x1,y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX,0.7,color,2)

        count+=1
        if count>=10:
            fps = count/(time.time()-t0)
            t0, count = time.time(), 0
        cv2.putText(frame,f"FPS: {fps:.1f}",(10,30),
                    cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,0),2)

        cv2.imshow("Anti-Spoofing Real-Time",frame)
        if cv2.waitKey(1)&0xFF==27: break
finally:
    stream.stop(); cv2.destroyAllWindows()
