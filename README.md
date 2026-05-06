# Violence Detection using YOLOv8

A real-time violence detection system that can identify violent behavior in images, videos, and live camera feeds using YOLOv8.

## Features

- **Multiple Input Modes**:
  - 📷 Image upload and analysis
  - 🎥 Video file processing
  - 🎥 Live camera feed analysis

- **Models**:
  - YOLO Nano (faster, less accurate)
  - YOLO Small (slower, more accurate)
  - YOLO (Faster, more accurate)

## Requirements
- Python 3.10.0
- OpenCV
- PyTorch
- Streamlit
- Ultralytics YOLOv8
- Pillow
- NumPy

## Installation

1. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Streamlit Web App (Recommended)
```bash
streamlit run app.py
```

### Command Line Interface
```bash
python main.py --source 0  # Webcam
python main.py --source video.mp4  # Video file
python main.py --source image.jpg  # Image file
```

## Project Structure

```
fight_detection_yolov8/
├── models/                    # Pre-trained YOLO models
│   ├── Yolo_nano_weights.pt   # Nano model weights
│   └── yolo_small_weights.pt  # Small model weights
├── outputs/                   # Output files
│   ├── output_sample04.mp4
│   ├── output_violence.gif
│   └── result_fight.png
├── uploads/                   # User uploads
│   ├── fight.png
│   ├── merged.mp4
│   ├── non_violence.mp4
│   └── violence.gif
├── weapon_model/             # Yolo weapon detection model
│   ├── best.pt
│   └── detector.py
├── app.py                    # Streamlit web application
├── live_test.py              # Tkinter desktop application
└── main.py                   # Command-line interface           
```

## How It Works

1. The system uses YOLOv8 object detection to identify violent behavior in visual data.
2. It can process:
   - Images (JPG, PNG)
   - Videos (GIF,MP4, AVI, MOV, MKV)
   - Live camera feeds
3. The model outputs bounding boxes around detected violent activities with confidence scores.

## Performance

| Model | Speed (FPS) | Accuracy | Size  |
|-------|------------|----------|-------|
| Nano  | ~30 FPS    | 85%      | 3.5MB |
| Small | ~15 FPS    | 92%      | 14MB  |

## Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [OpenCV](https://opencv.org/)
- [Streamlit](https://streamlit.io/)
- [Flask](https://flask.palletsprojects.com/)
