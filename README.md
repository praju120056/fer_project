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
```bash
git clone https://github.com/praju120056/fer_project.git
cd fer_project
Install requirements:
bash
Copy
Edit
pip install -r requirements.txt
Note: Dlib and OpenCV dependencies may require system-level packages. Refer to this guide if needed.

🧪 Usage
To run the base demo (gaze tracking):

bash
Copy
Edit
python example.py
To test emotion classification (coming soon):

bash
Copy
Edit
python emotion_demo.py
🤖 Emotion Classes (Target)
Happy 😀

Sad 😢

Angry 😠

Surprise 😲

Neutral 😐

Disgust 🤢

Fear 😨

🗂️ Project Structure (in progress)
bash
Copy
Edit
/data/            # Processed datasets
/models/          # Trained CNN weights
/src/             # Custom emotion recognition logic
/notebooks/       # Prototyping & training experiments
example.py        # Base gaze tracking demo
emotion_demo.py   # Emotion classifier integration (coming soon)
README.md
requirements.txt
🙋‍♂️ Credits & Fork Info
Original base project by Antoine Lamé

This fork by Prajakth N Kumar (BMSCE, Bangalore)
Currently developing extensions for academic exploration and portfolio purposes.

For feedback, collaboration, or just to say hi:
📧 prajakth.kumar@gmail.com
🔗 LinkedIn | GitHub

📜 License
This project retains the original MIT License. Modifications and extensions fall under the same terms.