
import cv2
import os


def extract_frames(video_path, output_folder, num_frames=10):
    os.makedirs(output_folder, exist_ok=True)

    video = cv2.VideoCapture(video_path)

    if not video.isOpened():
        raise ValueError("Unable to open video")

    total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        video.release()
        raise ValueError("Video contains no readable frames")

    frame_indices = [
        int(i * (total_frames - 1) / max(num_frames - 1, 1))
        for i in range(num_frames)
    ]

    extracted_count = 0

    for index, frame_number in enumerate(frame_indices):
        video.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        success, frame = video.read()

        if success:
            frame_path = os.path.join(
                output_folder, f"frame_{index + 1}.jpg"
            )
            cv2.imwrite(frame_path, frame)
            extracted_count += 1

    video.release()

    return extracted_count
