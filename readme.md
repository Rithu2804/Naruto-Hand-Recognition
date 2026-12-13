Naruto Hand Gesture Recognition

A Python-based computer vision project that recognizes Naruto hand signs in real time using a webcam and triggers corresponding Jutsu visual effects.

The project combines OpenCV and MediaPipe to detect hand landmarks, analyze finger positions, and recognize specific hand gestures.

Features

Real-time hand tracking using a webcam.

Hand landmark detection using MediaPipe.

Finger position analysis for gesture recognition.

Recognition of Naruto-inspired hand signs.

Real-time visual effects based on recognized gestures.

Supported Jutsu

Hand Sign|Jutsu|Effect

Ram|Fire Style|Fire effect

Hare|Chidori|Lightning effect

Technologies Used

Python

OpenCV

MediaPipe

NumPy

Project Structure

Naruto-Hand-Gesture-Recognition/
│

├── main.py

├── HandTrackingModule.py

├── test1.png

├── chidori.png

├── requirements.txt

├── README.md

└── .gitignore


Installation and Setup

1. Clone the repository
   
git clone https://github.com/Rithu2804/Naruto-Hand-Recognition.git

2. Navigate to the project directory

cd Naruto-Hand-Recognition

3. Create a virtual environment

python -m venv handenv

4. Activate the virtual environment
   
For Windows:
handenv\Scripts\activate

5. Install dependencies

pip install -r requirements.txt

6. Run the project
   
python main.py

Make sure your webcam is connected and accessible.

How It Works

1. The webcam captures real-time video.

2. MediaPipe detects hand landmarks.

3. Finger positions and landmark coordinates are analyzed.

4. The system identifies the corresponding hand sign.

5. The associated Jutsu visual effect is displayed on the screen.

Acknowledgements

This project was developed as a hands-on exploration of computer vision, hand gesture recognition, and real-time visual effects using Python.

Author
Rithanya K

