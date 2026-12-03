
import cv2
import os


def get_video_info(video_path):
    if not os.path.exists(video_path):
        raise FileNotFoundError("Video file not found")

    video = cv2.VideoCapture(video_path)

    if not video.isOpened():
        raise ValueError("Unable to open video")

    fps = video.get(cv2.CAP_PROP_FPS)
    total_frames = video.get(cv2.CAP_PROP_FRAME_COUNT)
    width = video.get(cv2.CAP_PROP_FRAME_WIDTH)
    height = video.get(cv2.CAP_PROP_FRAME_HEIGHT)

    duration = total_frames / fps if fps > 0 else 0

    video.release()

    return {
        "fps": fps,
        "total_frames": int(total_frames),
        "width": int(width),
        "height": int(height),
        "duration_seconds": round(duration, 2)
    }
