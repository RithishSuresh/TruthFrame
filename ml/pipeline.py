
import os
from ml.video_processor import get_video_info
from ml.frame_extractor import extract_frames
from ml.preprocessor import preprocess_frames


def process_video(video_path, output_folder, num_frames=10):
    print("Starting TruthFrame AI video processing...")

    # Step 1: Get video information
    video_info = get_video_info(video_path)

    print("Video information collected.")

    # Step 2: Extract frames
    frame_folder = os.path.join(output_folder, "frames")

    extracted_count = extract_frames(
        video_path,
        frame_folder,
        num_frames
    )

    print(f"Extracted {extracted_count} frames.")

    # Step 3: Get frame paths
    frame_paths = [
        os.path.join(frame_folder, f"frame_{i + 1}.jpg")
        for i in range(extracted_count)
    ]

    # Step 4: Preprocess frames
    processed_frames = preprocess_frames(frame_paths)

    print("Frame preprocessing completed.")

    return {
        "video_info": video_info,
        "extracted_frames": extracted_count,
        "processed_frames": processed_frames
    }
