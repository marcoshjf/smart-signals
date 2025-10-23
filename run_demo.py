
import cv2, numpy as np
from src.vision.infer_yolo import VisionDetector
from src.fusion.late_fusion import fuse
from src.control.traffic_controller import TrafficController

def main():
    # substitua pelo caminho do seu vídeo (ex: 'data/demo/criciuma_clip.mp4')
    cap = cv2.VideoCapture("data/demo/criciuma_clip.mp4")
    vis = VisionDetector("runs/detect/train/weights/best.pt", conf=0.35)
    ctrl = TrafficController()

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        dets = vis.infer_frame(frame)
        p_ns = p_ew = 0.0
        conf_sum = 0.0
        cnt = 0

        # analisa as detecções do YOLO
        for d in dets:
            if d["label"] in ("emergency_vehicle", "ambulance", "police", "fire_truck"):
                cnt += 1
                conf_sum += d["conf"]
                x1, y1, x2, y2 = d["bbox"]
                x_center = (x1 + x2) / 2
                # define eixo N-S ou E-W com base na posição horizontal
                if x_center < frame.shape[1] / 2:
                    p_ns = max(p_ns, d["conf"])
                else:
                    p_ew = max(p_ew, d["conf"])

        conf_mean = conf_sum / max(cnt, 1) if cnt > 0 else 0.5

        # sem áudio nesta demo → usa p_aud=0.5 (neutro)
        score_ns = fuse(p_ns, 0.5, conf_mean, 10.0)
        score_ew = fuse(p_ew, 0.5, conf_mean, 10.0)

        # atualiza controlador de semáforo
        phase = ctrl.step(score_ns, score_ew)

        # desenha fase atual no vídeo
        cv2.putText(frame, f"Phase: {phase.name}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("demo", frame)

        if cv2.waitKey(1) == 27:  # ESC para sair
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
