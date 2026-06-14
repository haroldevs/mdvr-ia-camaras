import cv2


def extract_first_frame(video_path, output_path):
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(f"No pude abrir el video: {video_path}")

    ret, frame = cap.read()
    cap.release()

    if not ret:
        raise RuntimeError("No pude leer el primer frame del video")

    saved = cv2.imwrite(str(output_path), frame)

    if not saved:
        raise RuntimeError(f"No pude guardar el frame en: {output_path}")

    print("Video abierto correctamente")
    print("Frame shape:", frame.shape)
    print(f"Frame guardado en: {output_path}")

    return output_path
