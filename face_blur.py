"""
Face Detection & Blur App
--------------------------
Detects faces in an image OR live webcam feed and blurs them for privacy.

Usage:
    python face_blur.py --image images/sample.jpg
    python face_blur.py --webcam
"""

import cv2
import argparse
import os

# Load OpenCV's built-in pretrained face detector (Haar Cascade)
FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def blur_faces(frame):
    """Detect faces in a frame and blur each detected region."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = FACE_CASCADE.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
    )

    for (x, y, w, h) in faces:
        face_region = frame[y:y + h, x:x + w]
        blurred = cv2.GaussianBlur(face_region, (51, 51), 30)
        frame[y:y + h, x:x + w] = blurred
        # Optional: draw a rectangle to show detection (comment out if not needed)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    return frame, len(faces)


def process_image(image_path):
    if not os.path.exists(image_path):
        print(f"Error: File not found -> {image_path}")
        return

    frame = cv2.imread(image_path)
    result, count = blur_faces(frame)

    os.makedirs("output", exist_ok=True)
    filename = os.path.basename(image_path)
    name_only = os.path.splitext(filename)[0]
    output_path = os.path.join("output", f"blurred_{name_only}.jpg")
    cv2.imwrite(output_path, result)

    print(f"Detected {count} face(s).")
    print(f"Saved result to: {output_path}")


def process_webcam():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not access webcam.")
        return

    print("Press 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        result, _ = blur_faces(frame)
        cv2.imshow("Face Blur - Live Feed", result)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Face Detection & Blur App")
    parser.add_argument("--image", type=str, help="Path to an image file")
    parser.add_argument("--webcam", action="store_true", help="Use live webcam feed")
    args = parser.parse_args()

    if args.image:
        process_image(args.image)
    elif args.webcam:
        process_webcam()
    else:
        print("Please provide --image <path> or use --webcam")