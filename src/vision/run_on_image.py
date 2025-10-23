import argparse, cv2
from src.vision.infer_yolo import infer_image_path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', required=True, help='caminho para pesos YOLO, ex: runs/detect/train/weights/best.pt')
    ap.add_argument('--image', required=True, help='caminho para a imagem de entrada')
    ap.add_argument('--out', default=None, help='(opcional) caminho para salvar a imagem anotada')
    ap.add_argument('--conf', type=float, default=0.35, help='limiar de confiança')
    args = ap.parse_args()

    dets, annotated = infer_image_path(args.weights, args.image, args.out, conf=args.conf)
    print('Detecções:')
    for d in dets:
        print(d)

    if args.out is None:
        # se não salvar, só mostra em janela (pode não abrir no Colab local)
        cv2.imshow('annotated', annotated)
        cv2.waitKey(0)

if __name__ == '__main__':
    main()
