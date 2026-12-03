'''
Component	Purpose
ResNet backbone	Extract features
FPN	Combine low-level spatial detail with high-level semantic information
Classification subnet	Predict object classes
Regression subnet	Refine bounding box coordinates


Focal Loss, which addresses the severe imbalance between foreground objects and background examples during dense object detection.

Feature Pyramid Network combines information from different layers of the backbone

Shallow layers have high spatial resolution but weaker semantic understanding. Deep layers have strong semantic understanding but lower spatial resolution.

good for detecting small objects, as it allows the model to leverage both low-level and high-level features.
'''

# No. FPN improves feature representations across scales. Anchor boxes define candidate bounding box shapes and sizes.

'''
Scenario Why RetinaNet may be suitable
Small objects in large images	FPN provides multiscale representations
Rare manufacturing defects	Focal Loss reduces easy-background dominance
Medical lesion detection	Useful for sparse foreground objects, with appropriate training
Satellite imagery	Strong multiscale feature extraction
Dense detection tasks	Handles large numbers of negative candidates
Offline image analysis	More compute can be allocated to each image
''' 


# foreground-background imbalance, difficult examples and FPN.



import torch
import cv2
from PIL import Image

from torchvision.models.detection import (
    retinanet_resnet50_fpn,
    RetinaNet_ResNet50_FPN_Weights
) 

weights = RetinaNet_ResNet50_FPN_Weights.DEFAULT 

model = retinanet_resnet50_fpn(weights=weights)
model.eval()  # Set the model to evaluation mode

img = cv2.imread("test.jpg")
rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

transform = weights.transforms()  # Get the default transforms for the model
tensor = transform(Image.fromarray(rgb))  # Apply the transforms to the input image, converting it to a tensor suitable for the RetinaNet model

with torch.no_grad():
    predictions = model([tensor])[0] # Run the model on the input tensor to obtain predictions, which include bounding boxes, scores, and labels for detected objects

names = weights.meta["categories"] # Get the class names associated with the model's predictions, which correspond to the categories of objects that the model can detect

for box, score, label in zip(
    predictions["boxes"],
    predictions["scores"],
    predictions["labels"]
):
    if score.item() < 0.5: # Filter out predictions with low confidence scores, keeping only those above a certain threshold (0.5 in this case) for further processing and visualization
        continue

    x1, y1, x2, y2 = map(int, box.tolist())  

    cv2.rectangle(
        img, (x1, y1), (x2, y2),
        (0, 255, 0), 2
    ) # Draw a rectangle around the detected object in the original image using the bounding box coordinates, with a green color and a thickness of 2 pixels

    cv2.putText(
        img,
        f"{names[label.item()]} {score.item():.2f}",
        (x1, max(20, y1-10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6, (0, 255, 0), 2
    )

cv2.imshow("RetinaNet", img)
cv2.waitKey(0)
cv2.destroyAllWindows()


'''
model.eval()	Sets inference behavior for layers such as BatchNorm
torch.no_grad()	Disables gradient tracking
weights.transforms()	Applies the weights' expected preprocessing
model([tensor])	Passes a list containing the image tensor
predictions["boxes"]	Bounding boxes
predictions["scores"]	Confidence scores
predictions["labels"]	Class IDs
'''