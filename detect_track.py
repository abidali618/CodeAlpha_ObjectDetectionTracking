import sys
import time
from pathlib import Path

import cv2
from ultralytics import YOLO


INPUT_VIDEO = "traffic_input.mp4"
OUTPUT_VIDEO = "traffic_output.mp4"
MODEL_NAME = "yolov8n.pt"
CONFIDENCE_THRESHOLD = 0.4
WINDOW_NAME = "CodeAlpha Task 4 - Object Detection & Tracking"


def load_model(model_name: str) -> YOLO:
    print(f"Loading model: {model_name}")
    return YOLO(model_name)


def open_video_capture(video_path: str) -> cv2.VideoCapture:
    if not Path(video_path).exists():
        print(f"Input video not found: {video_path}")
        sys.exit(1)

    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        print(f"Failed to open video: {video_path}")
        sys.exit(1)

    return capture


def create_video_writer(capture: cv2.VideoCapture, output_path: str) -> cv2.VideoWriter:
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    return cv2.VideoWriter(output_path, fourcc, fps, (width, height))


def process_video(model: YOLO, capture: cv2.VideoCapture, writer: cv2.VideoWriter) -> int:
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_index = 0
    start_time = time.time()

    while True:
        success, frame = capture.read()
        if not success:
            break

        frame_index += 1

        results = model.track(
            frame,
            persist=True,
            conf=CONFIDENCE_THRESHOLD,
            verbose=False,
        )

        annotated_frame = results[0].plot()
        writer.write(annotated_frame)

        cv2.imshow(WINDOW_NAME, annotated_frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        if frame_index % 30 == 0 or frame_index == total_frames:
            elapsed = time.time() - start_time
            progress = f"{frame_index}/{total_frames}" if total_frames else f"{frame_index}"
            print(f"Processed frame {progress} | Elapsed: {elapsed:.1f}s")

    return frame_index


def main() -> None:
    model = load_model(MODEL_NAME)
    capture = open_video_capture(INPUT_VIDEO)
    writer = create_video_writer(capture, OUTPUT_VIDEO)

    print("Starting object detection and tracking...")
    processed_frames = process_video(model, capture, writer)

    capture.release()
    writer.release()
    cv2.destroyAllWindows()

    print(f"Completed. {processed_frames} frames processed.")
    print(f"Output saved to: {OUTPUT_VIDEO}")


if __name__ == "__main__":
    main()