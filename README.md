# 🎯 AI Object Detection and Tracking

A real-time object detection and tracking system built with **YOLOv8** and **OpenCV**. Developed as part of the **CodeAlpha Artificial Intelligence Internship** (Task 4 — Object Detection and Tracking).

## 📌 Project Overview

This project takes a video file as input, detects objects in every frame using a pre-trained YOLOv8 model, and tracks each object across frames by assigning it a consistent tracking ID. The output is a new video with bounding boxes, class labels, and tracking IDs drawn on every detected object.

## ✨ Features

- 🎥 Real-time object detection on video files
- 🆔 Consistent object tracking across frames using YOLOv8's built-in tracker (ByteTrack)
- 📦 Bounding boxes with class labels and tracking IDs
- 💾 Automatically saves an annotated output video
- 🖥️ Live preview window while processing
- 📊 Frame-by-frame progress logging in the terminal

## 🛠️ Tech Stack

- **Python**
- **OpenCV** — video reading, writing, and frame handling
- **Ultralytics YOLOv8** — object detection and tracking
- **PyTorch** — deep learning framework used under the hood by YOLOv8

## 📂 Project Structure

```
CodeAlpha_ObjectDetectionTracking/
├── detect_track.py       # Main detection and tracking script
├── input_video.mp4       # Sample input video
├── requirements.txt      # Python dependencies
├── .gitignore             # Files excluded from Git
└── README.md              # Project documentation
```

## 🧠 How It Works

1. Loads a pre-trained YOLOv8 model (`yolov8n.pt`)
2. Reads the input video frame by frame using OpenCV
3. Runs detection and tracking on each frame
4. Draws bounding boxes, class labels, and tracking IDs on detected objects
5. Writes the annotated frames to an output video
6. Displays a live preview window during processing (press `q` to stop early)

## 🚀 How to Run Locally

1. **Clone the repository**

   ```
   git clone https://github.com/abidali618/CodeAlpha_ObjectDetectionTracking.git
   cd CodeAlpha_ObjectDetectionTracking
   ```

2. **Create a virtual environment**

   ```
   python -m venv venv
   ```

3. **Activate the virtual environment**

   Windows:

   ```
   .\venv\Scripts\Activate
   ```

4. **Install dependencies**

   ```
   pip install -r requirements.txt
   ```

5. **Add your input video**

   Place a video file named `input_video.mp4` in the project folder.

6. **Run the script**

   ```
   python detect_track.py
   ```

   The processed video will be saved as `output_video.mp4` in the same folder.

## 📸 Demo

A video walkthrough of this project is available on LinkedIn.

## 👨‍💻 Developer

**Abid Ali**  
CodeAlpha Artificial Intelligence Internship

## 📜 License

This project is developed for educational purposes as part of the CodeAlpha internship program.
