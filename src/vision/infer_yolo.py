
from ultralytics import YOLO

class VisionDetector:
    def __init__(self, weights_path: str, conf: float = 0.35):
        self.model = YOLO(weights_path)
        self.conf = conf

    def infer_frame(self, frame_bgr):
        results = self.model.predict(source=frame_bgr, conf=self.conf, verbose=False)[0]
        detections = []
        for box in results.boxes:
            cls = int(box.cls.item())
            name = results.names[cls]
            conf = float(box.conf.item())
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            detections.append({"label": name, "conf": conf, "bbox": (x1, y1, x2, y2)})
        return detections


import cv2

def draw_detections(frame_bgr, detections, color=(0,255,0), thickness=2):
    for d in detections:
        x1,y1,x2,y2 = d['bbox']
        label = f\"{d['label']} {d['conf']:.2f}\"
        cv2.rectangle(frame_bgr, (x1,y1), (x2,y2), color, thickness)
        cv2.putText(frame_bgr, label, (x1, max(20, y1-10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return frame_bgr

def infer_image_path(weights_path, img_path, out_path=None, conf=0.35):
    \"""
    Lê uma imagem do disco, roda YOLO e (opcionalmente) salva a imagem anotada.
    \"""
    det = VisionDetector(weights_path, conf=conf)
    frame = cv2.imread(img_path)             # BGR
    detections = det.infer_frame(frame)      # YOLO faz resize/normalize interno
    annotated = draw_detections(frame, detections)
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(out_path, annotated)
    return detections, annotated
