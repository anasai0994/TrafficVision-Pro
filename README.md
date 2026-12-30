# TrafficVision Pro

An AI-powered road video analytics dashboard built with Streamlit, YOLOv8 and OpenCV.

## Features
- Upload MP4, MOV, AVI or MKV road videos.
- Detect and track cars, motorcycles, buses and trucks with YOLOv8 + ByteTrack.
- Detect and highlight lane boundaries with OpenCV (Canny + Hough transform).
- View an annotated MP4 output.
- View vehicle breakdown, frame-level analytics and processing details.
- Download the processed video and CSV frame report.
- Adjustable detection confidence, model image size and processing width.

## Run locally / in Google Colab
Install the requirements:
```bash
pip install -r requirements.txt
```
Run the Streamlit app:
```bash
streamlit run app.py
```

The included `TrafficVision_Pro_Colab.ipynb` notebook installs dependencies, starts the app and opens the Colab proxy URL.

## Deploy on Streamlit Community Cloud
1. Create a new public GitHub repository.
2. Upload `app.py`, `requirements.txt`, `README.md` and the `.streamlit` folder.
3. In Streamlit Community Cloud, choose the new repository.
4. Set branch to `main` and main file path to `app.py`.
5. Deploy.

## Notes
- The first run downloads the YOLOv8n model weights automatically.
- Start with a short road video (10–30 seconds) for testing.
- Free cloud deployments have limited CPU and memory. Large videos may take a long time or exceed available resources.
- Lane detection is a classical computer-vision estimate and can vary with lighting, weather, road markings and camera angle.
- Vehicle totals are tracking-based estimates; tracking IDs can occasionally change or be lost in crowded scenes.
