
from ultralytics import YOLO
from .utils import save_yaml, yolo_data_yaml

def main():
    data_cfg = yolo_data_yaml("data/images")
    save_yaml(data_cfg, "data/roboflow/data.yaml")

    model = YOLO("yolov8n.pt")
    model.train(
        data="data/roboflow/data.yaml",
        imgsz=640,
        epochs=100,
        batch=16,
        patience=20,
        lr0=0.01,
        cosine=True,
        weight_decay=5e-4,
        mosaic=1.0,
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
        device=0
    )
    model.val()
    model.export(format="onnx", opset=12, dynamic=True)

if __name__ == "__main__":
    main()
