import cv2
import os
import sys

def extract_frames(video_path, output_folder, frame_rate=10):  # Extract every 'frame_rate' frames
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file: {video_path}")
        return

    os.makedirs(output_folder, exist_ok=True)
    frame_count = 0
    success, frame = cap.read()
    while success:
        if frame_count % frame_rate == 0:
            frame_name = f"frame_{frame_count:04d}.jpg"
            output_path = os.path.join(output_folder, frame_name)
            cv2.imwrite(output_path, frame)
        success, frame = cap.read()
        frame_count += 1

    cap.release()
    print(f"Extracted frames from {video_path} to {output_folder}")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python extract_frames.py <video_path> <output_folder>")
        sys.exit(1)
    video_path = sys.argv[1]
    output_folder = sys.argv[2]
    extract_frames(video_path, output_folder)