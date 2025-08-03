# Emotion Recognition via Gaze and Facial Features

![made-with-python](https://img.shields.io/badge/Made%20with-Python-1f425f.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

This project is a fork and extension of [Antoine Lamé’s GazeTracking](https://github.com/antoinelame/GazeTracking), reworked to explore real-time **facial emotion recognition** using gaze direction and facial feature inputs.

Currently under development, this adaptation integrates a custom CNN model for emotion classification and is being designed with future support for synthetic data augmentation and improved accuracy through feature fusion.

---

## 🔍 Overview

The aim is to build a real-time system that can:
- Track gaze and eye movement using webcam input
- Extract facial features and classify user emotions (e.g., happy, sad, angry)
- Utilize CNN-based classification models (PyTorch) for real-time inference
- Eventually integrate GAN-based synthetic data augmentation

---

## 🚀 Features (Planned & In Progress)

- ✅ Gaze tracking via webcam (base repo functionality)
- ✅ Pupil position and gaze direction analysis
- 🔄 Integration of emotion classification CNN
- 🔄 Facial landmark-based feature extraction
- ⏳ GAN-generated data augmentation (Planned)
- ⏳ Flask-based demo deployment (Planned)

---

## 💻 Installation

Clone this project:
```
git clone https://github.com/praju120056/fer_project.git
cd fer_project
```
Install requirements(use anaconda preferrably):
PIP:
```
pip install -r requirements.txt
#for pip installs
```
ANACONDA:
Install these dependencies (NumPy, OpenCV, Dlib):
```
conda env create --file environment.yml
#After creating environment, activate it
conda activate GazeTracking
```

Note: Dlib and OpenCV dependencies may require system-level packages. Refer to this guide if needed.

🧪 Usage
To run the base demo (gaze tracking):

python example.py
To test emotion classification (coming soon):
```
python emotion_demo.py
```

## 🎯 Target Emotions

This model is designed to classify facial expressions into the following categories:

- Happy 😀  
- Sad 😢  
- Angry 😠  
- Surprise 😲  
- Fear 😨  
- Neutral 😐  
- Frustration 😤  
- Confusion 🤔

## 🗂️ Project Structure (in progress
```
GAZETRACKING/  
├── gaze_tracking/ # Core gaze tracking module  
│ ├── init.py  
│ ├── calibration.py # Calibration logic for gaze detection  
│ ├── eye.py # Eye tracking logic  
│ ├── gaze_tracking.py # Main tracking class  
│ ├── pupil.py # Pupil detection functions  
│ └── pycache/ # Compiled Python bytecode  
├── integrated_code2.py # Experimental script integrating emotion recognition  
├── example.py # Demo script for basic usage  
├── requirements.txt # Python dependencies  
├── environment.yml # Conda environment setup  
├── Dockerfile # Docker setup for containerization  
├── build_and_run.sh # Shell script to build and run the app  
├── README.md # You’re reading it!  
├── LICENSE # MIT License info  
└── .gitignore # Files/folders Git should ignore  
```

🙋‍♂️ Credits & Fork Info
Original base project by Antoine Lamé

This fork by Prajakth N Kumar (BMSCE, Bangalore)
Currently developing extensions for academic exploration and portfolio purposes.

For feedback, collaboration, or just to say hi:
📧 prajakth.kumar@gmail.com

📜 License
This project retains the original MIT License. Modifications and extensions fall under the same terms.
