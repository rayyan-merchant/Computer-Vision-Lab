# pip install ultralytics opencv-python


import cv2
from ultralytics import YOLO

model = YOLO("yolov8n.pt")

cap = cv2.VideoCapture(0)  #webcam
cap1 = cv2.VideoCapture("video.mp4")  #video file

cap.set(3, 640)  # Set the width of the video capture to 640 pixels
cap.set(4, 480)  # Set the height of the video capture to 480 pixels

while True:
    success, frame = cap.read()  # Read a frame from the webcam

    if not success:
        break

    results = model(frame, confidence=0.5, verbose=False)  # Run YOLOv8 detection on the frame with a confidence threshold of 0.5

    for result in results:
        for box in result.boxes:  # result.boxes contains the detected bounding boxes
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())   # Get the coordinates of the bounding box
            # x2, y2, w, h = map(int, box.xywh[0].tolist())  # Get the coordinates of the bounding box in xywh format
            confidence = float(box.conf[0])   # Get the confidence score of the detection
            label = int(box.cls[0])       # Get the label of the detection
            class_id = int(box.cls[0])   # Get the class ID of the detection

            #model_name = model.model.names[label]  # Get the name of the detected class
            
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)  # Draw a rectangle around the detected object 
            cv2.putText(frame,f"Label: {label}, " f"Class: {class_id}, Conf: {confidence:.2f}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)  # Put the label, class ID, and confidence score on the frame

    cv2.imshow("YOLOv8 Detection", frame)  # Display the frame with the detections

    if cv2.waitKey(1) & 0xFF == ord('q'):  # Break the loop if 'q' is pressed
        break

cap.release()  # Release the webcam
cap1.release()  # Release the video file
cv2.destroyAllWindows()




# If the exam only asks you to perform detection without manually extracting coordinates:

import cv2
from ultralytics import YOLO

model = YOLO("yolov8n.pt")
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    if not ret:
        break

    result = model(frame, verbose=False)[0]

    cv2.imshow("YOLO", result.plot()) # Display the frame with the detections

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()


# even simpler version:
from ultralytics import YOLO

model = YOLO("yolov8n.pt")
model.predict(source=0, show=True)


# Requirement	Code
# Detect only people	model(frame, classes=[0])
# Detect only cars	model(frame, classes=[2])
# Detect cars and motorcycles	model(frame, classes=[2, 3])
# Confidence above 70%	model(frame, conf=0.7)
# Change NMS threshold	model(frame, iou=0.6)
# Reduce inference resolution	model(frame, imgsz=320)
# Run on CPU	model(frame, device="cpu")
# Run on first CUDA GPU	model(frame, device=0)
# Count detections	len(result.boxes)
# Use recorded video	cv2.VideoCapture("video.mp4")
# Detect objects in image	model("image.jpg")
# count detections in image	len(result.boxes)



results = model(frame, stream=True) # Stream the results for real-time processing



#  YOLOv3 using OpenCV DNN

import cv2

net = cv2.dnn.readNetFromDarknet(
    "yolov3.cfg",  # network architecture
    "yolov3.weights"  # trained weights
)

with open("coco.names") as f:
    names = f.read().splitlines()

model = cv2.dnn_DetectionModel(net)  # Create a detection model using the YOLOv3 network and weights

model.setInputParams(  # Set the input parameters for the detection model
    size=(416, 416),
    scale=1 / 255.0,
    swapRB=True
)

img = cv2.imread("test.jpg")    

classes, scores, boxes = model.detect(  # Detect objects in the image using the detection model
    img,
    confThreshold=0.5,
    nmsThreshold=0.4
)

for cls, score, box in zip(classes, scores, boxes):
    x, y, w, h = box

    cv2.rectangle(
        img, (x, y), (x+w, y+h),
        (0, 255, 0), 2
    )

    cv2.putText(
        img,
        f"{names[int(cls)]} {float(score):.2f}",
        (x, max(20, y-10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6, (0, 255, 0), 2
    )

cv2.imshow("YOLOv3", img)
cv2.waitKey(0)
cv2.destroyAllWindows()


# a blob is an input tensor that is preprocessed and formatted for input into a deep learning model. In the context of computer vision and deep learning, a blob is typically a multi-dimensional array that represents an image or a batch of images in a format suitable for processing by a neural network.
blob = cv2.dnn.blobFromImage(
    img,
    scalefactor=1/255.0,
    size=(416, 416),
    swapRB=True,
    crop=False
)

net.setInput(blob)

outputs = net.forward(
    net.getUnconnectedOutLayersNames()
)