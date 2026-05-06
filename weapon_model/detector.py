from ultralytics import YOLO
import os

def main():
    # Load trained model
    model = YOLO(r"best.pt")

    # ✅ Correct way to override class names (display only)
    model.model.names = {
        0: "human",    # criminal → human
        1: "person",
        2: "weapon"
    }

    # INPUT: single image
    source_path = r"image.png"

    # OUTPUT folder
    output_dir = "results"
    os.makedirs(output_dir, exist_ok=True)

    # Run prediction
    model.predict(
        source=source_path,
        conf=0.4,
        device=0,
        save=True,
        project=output_dir,
        name="predictions",
        exist_ok=True
    )

    print(f"Results saved in: {output_dir}/predictions")

if __name__ == "__main__":
    main()