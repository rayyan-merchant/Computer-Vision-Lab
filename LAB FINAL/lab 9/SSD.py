import cv2
import tensorflow as tf

detector = tf.saved_model.load(
    "ssd_mobilenet_v2_fpnlite_320x320/saved_model"
)   # Load the pre-trained SSD MobileNet V2 model from the specified path

img = cv2.imread("test.jpg")

rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

input_tensor = tf.convert_to_tensor(rgb)  # Convert the RGB image to a TensorFlow tensor, which is the input format required by the SSD MobileNet V2 model
input_tensor = input_tensor[tf.newaxis, ...]  # Add a new axis to the tensor to create a batch dimension, as the model expects input in batches (even if it's just one image)

detections = detector(input_tensor)  # Run the detection model on the input tensor to obtain the detection results, which include information about detected objects, their classes, scores, and bounding boxes

ymin, xmin, ymax, xmax = detections["detection_boxes"][0].numpy().T  # Extract the bounding box coordinates for the detected objects from the detection results and transpose them for easier access

print(detections["detection_classes"]) 
print(detections["detection_scores"])
print(detections["detection_boxes"])
print(detections["num_detections"])  
# Print the detection results, including the classes of detected objects, their confidence scores, bounding box coordinates, and the total number of detections

# The values are normalized, so convert them back into pixel coordinates

h, w = img.shape[:2]

box = (ymin, xmin, ymax, xmax)
ymin, xmin, ymax, xmax = box

x1 = int(xmin * w)
y1 = int(ymin * h)
x2 = int(xmax * w)
y2 = int(ymax * h)


# hard negative mining is a technique used in machine learning, particularly in the context of object detection and classification tasks, to improve the performance of a model by focusing on difficult or challenging examples during training. In many datasets, there is often an imbalance between positive and negative samples, where positive samples represent the objects of interest (e.g., cars, pedestrians) and negative samples represent background or non-object regions. Hard negative mining addresses this imbalance by selectively choosing negative samples that are more likely to be misclassified by the model.
# hard negativd mining selcts difficult negative examples and discard many easy negatives

