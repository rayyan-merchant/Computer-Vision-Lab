'''
One-Shot Learning (OSL) 
uses existing knowledge, semantic descriptions, attributes or vision-language embeddings.

It may perform poorly when concepts are extremely domain-specific, visually similar, poorly described or absent from the model's prior knowledge.
'''


from ultralytics import YOLOWorld

model = YOLOWorld("yolov8s-world.pt")  # Load the pre-trained YOLOv8 World model, which is designed for one-shot learning tasks, allowing it to recognize new object classes based on a single example or description

model.set_classes([
    "safety helmet",
    "laboratory equipment",
    "fire extinguisher"
])  # Set the specific classes that the model should recognize, which in this case are "safety helmet", "laboratory equipment", and "fire extinguisher"

results = model.predict("test.jpg")
results[0].show()


'''
One-Shot Learning (OSL) is a machine learning paradigm that enables models to recognize and classify new object classes based on a single example or a few examples. It leverages existing knowledge, semantic descriptions, attributes, or vision-language embeddings to generalize to unseen classes. However, OSL may struggle in scenarios where concepts are extremely domain-specific, visually similar, poorly described, or absent from the model's prior knowledge.
It compares the new image with the reference.


A Siamese Network consists of two branches with the same architecture and shared weights.
A Siamese Network usually verifies or matches objects. It does not automatically generate object bounding boxes unless it is integrated with a localization or detection syste
'''

import torch
import torch.nn.functional as F

def contrastive_loss(out1, out2, label, margin=1.0):

    dist = F.pairwise_distance(out1, out2)

    loss = (
        (1-label) * dist.pow(2)
        + label * torch.clamp(
            margin-dist, min=0
        ).pow(2)
    )

    return loss.mean()


import torch
import torch. nn as nn
import torch. nn. functional as F

class SiameseNet(nn.Module):
    def __init__(self):
        super(SiameseNet, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, 3), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3), nn.ReLU(), nn.MaxPool2d(2)
        )
        self.fc = nn.Sequential(
            nn.Linear(32 *6 *6, 128),nn.ReLU(),nn.Linear(128, 64)
        )

    def forward_one(self, x):
        x = self.conv(x)
        x = self.fc(x)
        return x

    def forward(self, input1, input2):
        out1 = self.forward_one(input1)
        out2 = self.forward_one(input2)
        return out1, out2


'''
Few-Shot Learning (FSL) is a machine learning paradigm that enables models to learn and generalize from a limited number of labeled examples for new classes. It is particularly useful in scenarios where acquiring large amounts of labeled data is challenging or impractical. FSL leverages prior knowledge, meta-learning techniques, and transfer learning to effectively recognize and classify new object classes with minimal training data.
In FSL, the model is typically trained on a base dataset with abundant labeled examples and then fine-tuned or adapted to new classes using only a few labeled examples. This approach allows the model to leverage its prior knowledge and learn to generalize to unseen classes, making it suitable for applications where data scarcity is a concern.

transfer learning or meta learning

A Prototypical Network creates a prototype (representative embedding) for each class, usually by averaging its support embeddings.
'''


import torch
import torch.nn.functional as F

def compute_prototypes(features, labels):

    classes = torch.unique(labels) 
    prototypes = []

    for cls in classes:
        cls_features = features[labels == cls]  # Select the features corresponding to the current class from the input features based on the provided labels, allowing the computation of a prototype for that specific class
        prototype = cls_features.mean(dim=0)  # Compute the prototype for the current class by averaging its support embeddings, resulting in a representative embedding that captures the characteristics of that class
        prototypes.append(prototype)  # Append the computed prototype to the list of prototypes, which will contain the representative embeddings for all classes in the input data

    return torch.stack(prototypes), classes  # Return the stacked prototypes as a tensor and the unique classes, providing a compact representation of the class prototypes and their corresponding labels for further processing or classification tasks


def classify_query(query, prototypes, classes):

    similarities = F.cosine_similarity(  
        query.unsqueeze(0),
        prototypes,
        dim=1
    )

    index = similarities.argmax()

    return classes[index].item()