'''
Instead of simply detecting where a person is, pose estimation helps determine what position the person's body is in.

Top-down	                                  Bottom-up
Detects people first	               Detects body joints first
Runs pose estimation per person	       Groups joints into people
Often precise for individual people	   Can scale better to crowds
Cost may increase with number of people  	Joint association can become difficult
'''


import cv2
import mediapipe as mp

mp_pose = mp.solutions.pose  # Initialize the pose solution
mp_drawing = mp.solutions.drawing_utils # Initialize the drawing utilities for visualizing pose landmarks

pose = mp_pose.Pose(
    static_image_mode=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)  # Initialize the pose estimation model with specified parameters:

cap = cv2.VideoCapture(0)  

while True:
    ret, frame = cap.read()

    if not ret:
        break

    rgb = cv2.cvtColor(
        frame, cv2.COLOR_BGR2RGB
    )

    results = pose.process(rgb)  # Process the RGB frame through the pose estimation model to obtain pose landmarks and other relevant information

    if results.pose_landmarks:  # If pose landmarks are detected in the frame, draw them on the original frame using the drawing utilities provided by MediaPipe
        mp_drawing.draw_landmarks(
            frame,
            results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS
        )

    cv2.imshow("Pose Estimation", frame)   # Display the frame with the drawn pose landmarks in a window titled "Pose Estimation"

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
pose.close()
cv2.destroyAllWindows()



'''
Code	Purpose
mp.solutions.pose	Access legacy pose module
static_image_mode=True	Treat input images independently
static_image_mode=False	Enable video-oriented tracking behavior
cv2.COLOR_BGR2RGB	Convert OpenCV's color format
pose.process(rgb)	Predict body landmarks
results.pose_landmarks	Predicted landmarks
POSE_CONNECTIONS	Specifies which joints to connect
draw_landmarks()	Draws keypoints and skeleton
'''

# EXTRACTING REAL-TIME COORDINATES OF BODY JOINTS
# INSIDE THE WHILE LOOP, AFTER PROCESSING THE FRAME:
if results.pose_landmarks:

    landmarks = results.pose_landmarks.landmark

    h, w = frame.shape[:2]

    elbow = landmarks[
        mp_pose.PoseLandmark.LEFT_ELBOW.value
    ]

    x = int(elbow.x * w)
    y = int(elbow.y * h)

    print(x, y, elbow.visibility)


# Joint-angle calculation
import numpy as np

def calculate_angle(a, b, c):

    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    ba = a - b
    bc = c - b

    denominator = (
        np.linalg.norm(ba)
        * np.linalg.norm(bc)
    )

    if denominator == 0:
        return None

    cosine = np.dot(ba, bc) / denominator
    cosine = np.clip(cosine, -1.0, 1.0)

    angle = np.arccos(cosine)

    return np.degrees(angle)



# Bicep curl counter
counter = 0
stage = None

# inside webcam loop, after processing the frame and extracting landmarks:
if angle is not None:
    if angle > 160:
        stage = "down"
    if angle < 30 and stage == "down":
        stage = "up"
        counter += 1
        print(counter)

# we need stage variable to keep track of the current position of the arm (up or down) and only increment the counter when the arm moves from the down position to the up position. This prevents multiple counts for a single curl and ensures accurate counting of bicep curls.


# yolo pose alternative
import cv2
from ultralytics import YOLO

model = YOLO("yolov8n-pose.pt")

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    if not ret:
        break

    result = model(frame, verbose=False)[0]

    if result.keypoints is not None:
        print(result.keypoints.xy)

    cv2.imshow("Pose", result.plot())

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()