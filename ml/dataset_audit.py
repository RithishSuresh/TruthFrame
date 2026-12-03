
import cv2
import pandas as pd
from pathlib import Path


def audit_dataset(csv_path="dataset/metadata/dataset.csv"):

    data = pd.read_csv(csv_path)
    results = []

    print("Starting TruthFrame AI dataset audit...\n")

    for _, row in data.iterrows():

        video_path = Path(row["video_path"])
        cap = cv2.VideoCapture(str(video_path))

        readable = False
        fps = 0
        frames = 0
        width = 0
        height = 0
        duration = 0

        if cap.isOpened():
            success, frame = cap.read()

            if success and frame is not None:
                readable = True
                fps = cap.get(cv2.CAP_PROP_FPS)
                frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

                if fps > 0:
                    duration = frames / fps

        cap.release()

        results.append({
            "filename": video_path.name,
            "label": row["class_name"],
            "readable": readable,
            "fps": round(fps, 2),
            "frames": frames,
            "width": width,
            "height": height,
            "duration_seconds": round(duration, 2)
        })

        print(
            f"{video_path.name}: "
            f"{'OK' if readable else 'UNREADABLE'}"
        )

    report = pd.DataFrame(results)

    output_path = Path("dataset/metadata/audit_report.csv")
    report.to_csv(output_path, index=False)

    print("\n--- DATASET AUDIT SUMMARY ---")
    print("Total videos:", len(report))
    print("Readable videos:", report["readable"].sum())
    print("Unreadable videos:", (~report["readable"]).sum())

    print("\nClass distribution:")
    print(report.groupby("label")["readable"].agg(["count", "sum"]))

    print("\nAudit report saved:", output_path)


if __name__ == "__main__":
    audit_dataset()
