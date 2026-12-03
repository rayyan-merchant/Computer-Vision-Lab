'''
region proposal

region proposal is a technique used in object detection to identify potential regions of interest (ROIs) in an image that may contain objects. It is a crucial step in many object detection algorithms, including the R-CNN (Region-based Convolutional Neural Network) family of models.

two stage detect
region proposal -> classification + box refinement
'''

'''
Selective Search is a region proposal algorithm that generates candidate object regions by combining hierarchical grouping and color similarity. It starts with an initial segmentation of the image into superpixels and then iteratively merges similar regions based on color, texture, and size. The result is a set of candidate bounding boxes that are likely to contain objects.

Advantages	Limitations
Fewer candidates than exhaustive sliding windows	Slow
Does not require training	Not optimized through neural network learning
Handles multiple object sizes	Depends on low-level image features
Class-independent proposals	Can miss important objects
Useful in early object detection systems	Difficult to use for high-FPS detection
'''


'''
It combines traditional region proposal generation with CNN-based feature extraction, object classification and bounding box regressio


'''