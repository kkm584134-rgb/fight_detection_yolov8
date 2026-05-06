from ultralytics import YOLO
import cv2
import sys
import os
import imageio

def run_fight_detection(source_path, model_choice="nano", save_output=False):
    # Choose the model
    if model_choice == "nano":
        model_path = "models/Yolo_nano_weights.pt"
    elif model_choice == "small":
        model_path = "models/yolo_small_weights.pt"
    else:
        print("Invalid model choice! Use 'nano' or 'small'.")
        return

    # Load the model
    print(f"Loading model: {model_path}")
    model = YOLO(model_path)

    # If input is image
    if os.path.splitext(source_path)[1].lower() in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]:
        results = model.predict(source_path, imgsz=640, conf=0.5)
        annotated = results[0].plot()
        cv2.imshow("Fight Detection", annotated)

        if save_output:
            out_path = "output_" + os.path.basename(source_path)
            cv2.imwrite(out_path, annotated)
            print(f"Saved result to {out_path}")

        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return

    # If input is webcam
    if source_path.isdigit():
        cap = cv2.VideoCapture(int(source_path))
    else:
        cap = cv2.VideoCapture(source_path)

    if not cap.isOpened():
        print("Error: Could not open source.")
        return

    # Prepare saving
    frames = []  # store annotated frames for GIF
    writer = None
    is_gif = source_path.lower().endswith(".gif")

    if save_output and not is_gif:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        base_name = os.path.splitext(os.path.basename(source_path))[0]
        out_path = f"output_{base_name}.mp4"
        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 10
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(out_path, fourcc, fps, (width, height))
        print(f"Saving output to {out_path}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Run YOLO inference
        results = model.predict(frame, imgsz=640, conf=0.5)
        annotated_frame = results[0].plot()

        # Display
        cv2.imshow("Fight Detection", annotated_frame)

        # Save
        if save_output:
            if is_gif:
                frames.append(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB))
            else:
                writer.write(annotated_frame)

        # Exit on 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    # If GIF, write at the end
    if save_output and is_gif:
        base_name = os.path.splitext(os.path.basename(source_path))[0]
        out_path = f"output_{base_name}.gif"
        imageio.mimsave(out_path, frames, fps=10)
        print(f"Saved GIF output to {out_path}")


if __name__ == "__main__":
    # Example usage:
    # python main.py fight.gif nano save
    if len(sys.argv) < 3:
        print("Usage: python main.py <source> <nano|small> [save]")
        print("Examples:")
        print("  python main.py 0 nano         # webcam with nano")
        print("  python main.py fight.mp4 small save  # video with small model, save output")
        print("  python main.py fight.gif nano save   # gif input, save gif output")
        print("  python main.py frame.jpg small save # image input, save annotated image")
    else:
        source_path = sys.argv[1]
        model_choice = sys.argv[2]
        save_output = len(sys.argv) > 3 and sys.argv[3].lower() == "save"
        run_fight_detection(source_path, model_choice, save_output)
