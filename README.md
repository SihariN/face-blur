# Face Detection & Blur App 🕵️‍♀️

A simple Computer Vision mini-project that detects human faces in an image or live webcam feed
and automatically blurs them for privacy protection.

## How it works
- Uses OpenCV's pretrained **Haar Cascade Classifier** to detect faces.
- Each detected face region is blurred using a **Gaussian Blur**.
- Works on both static images and a real-time webcam feed.

## Tech Stack
- Python 3
- OpenCV (`opencv-python`)

## Setup

1. Clone the repo:
```bash
   git clone <your-repo-url>
   cd face-blur-cv
```

2. Install dependencies:
```bash
   pip install -r requirements.txt
```

## Usage

**Blur faces in an image:**
```bash
python face_blur.py --image images/sample.jpg
```
The blurred result is saved automatically to the `output/` folder.

**Blur faces live via webcam:**
```bash
python face_blur.py --webcam
```
Press `q` to quit the live feed window.

## Example
| Original | Blurred |
|----------|---------|
| ![original](screenshots/original.png) | ![blurred](screenshots/blurred.png) |

## Future Improvements
- Swap Haar Cascade for a more accurate DNN-based face detector.
- Add a toggle to blur everything *except* faces (background blur).
- Build a simple web UI using Streamlit or Flask.
