# CV lab exam toolkit (Labs 3–9)
Open the topic .py file, change IMAGE near the top or paths and parameters in the main block, run independently. No framework or package structure is required; original_rcnn.py imports the sibling selective_search.py. Run from a writable folder: outputs are saved in the working directory. `comparison.png` is overwritten by subsequent displays. The samples are synthetic smoke-test inputs, not exam data.
## Setup before exam
Python 3.10/3.11 recommended. Install opencv-contrib-python, numpy, matplotlib, pandas, PyWavelets, scikit-learn, pillow, torch and torchvision (matching builds). Install ultralytics / TensorFlow / MediaPipe only if needed for your original Lab 9. Avoid installing multiple OpenCV wheels together. For offline use, cache pretrained weights and test imports; COLMAP requires separate installation.
## Topic index

### Lab 3
- `linear_affine.py` — Tasks 1–7: scale, rotation, shear, translation, rigid, similarity, general affine; no clipping for fitted canvas.
- `perspective_homography.py` — Tasks 8–10: document unwarp, manual four-point panorama and painting insertion.

### Lab 4
- `histogram_features.py` — HOG, LBP, color histograms, edge direction (HED), intensity gradients (HIG), texture energy/contrast.
- `filtering_convolution.py` — Mean/Gaussian/median/bilateral/sharpen/Gabor filters, manual valid/same/stride convolution and correlation.
- `edges_corners.py` — Sobel, Prewitt, Scharr, Laplacian/LoG zero crossings, Canny, Harris and Shi-Tomasi.
- `texture_energy_contrast.py` — Manual-specific local texture energy (sum of squares), contrast (std), histograms and material comparison.

### Lab 5
- `thresholding.py` — Tasks 1–3: global, adaptive mean/Gaussian, Otsu, histogram, parameter sweeps for uneven lighting.
- `hsv_color_segmentation.py` — Task 4: isolate a colored object; compare restrictive and wider HSV ranges.
- `canny_thresholds.py` — Task 5: compare three low/high threshold pairs for strong/weak boundaries.
- `region_growing.py` — Task 6: seeded connected region growing, two seeds and three intensity thresholds.
- `watershed.py` — Tasks 7–8: marker watershed for touching coins; four distance thresholds and counts.
- `kmeans_segmentation.py` — Task 9: K-means color clustering with K=2,4,6; optional spatial features.
- `compare_methods.py` — Task 10: compare three classical segmentation approaches on the same unknown image.

### Lab 6
- `wavelets.py` — CWT, DWT, inverse transform, wavelet packets, image denoising and sensor anomaly detection.
- `hough_lines_circles.py` — Hough standard/probabilistic lines, lane ROI, Hough circles and coin count.
- `sift_matching.py` — SIFT features, BF/FLANN matching, Lowe ratio, RANSAC homography, object localization, webcam recognition.
- `sift_panorama.py` — Automatic SIFT panorama: adjacent images, ratio test, RANSAC and translated canvas.
- `screen_security.py` — Screen boundaries using Hough lines and quadrilateral verification; zone intrusion from new boundaries.

### Lab 7
- `transformations_2d_3d.py` — 2D transformations, homogeneous coordinates, 3D rotation/translation/scale and cube visualization.
- `perspective_correction.py` — Tilt simulation, reverse homography, document unwarping and 3D pinhole projection.
- `camera_calibration.py` — Calibrate checkerboard, reprojection error, save parameters, undistort image or webcam.
- `colmap_reconstruction.py` — COLMAP SfM and MVS workflow: feature extraction, matching, sparse, dense and mesh.

### Lab 8
- `selective_search.py` — R-CNN region proposals: Selective Search, draw RoIs, calculate IoU and NMS.
- `fast_rcnn_roi.py` — Fast R-CNN core: shared CNN feature map, external RoIs, RoI pooling/align and two heads (educational forward demo).
- `annotations.py` — Dataset inspection, validate bounding boxes, visualize GT, CSV to legacy Keras format, split by image.
- `faster_rcnn.py` — Pretrained Faster R-CNN image/video inference, custom CSV dataset, transfer learning and save/load.

- `original_rcnn.py` — original-style Selective Search + CNN crops + class-specific SVMs + box regression + NMS (frozen-feature teaching baseline; imports sibling selective_search.py).

### Lab 9 (original files preserved)
Yolo.py, SSD.py, retinaNet.py, OSL.py, pose_estimation.py, metrics.py. These are your original reference snippets, not newly validated scripts. In Yolo.py change `confidence=0.5` to `conf=0.5`; xywh is center-x, center-y, width, height. Run the selected block, not the entire file.
## Source / task mapping
Lab 3: all ten tasks (linear_affine + perspective_homography). Lab 4: manual includes material texture task; local energy/contrast script plus LBP/GLCM. Lab 5: all ten tasks; no deep learning segmentation or external segmentation library. Lab 6: filename Lab Manual 06 has Lab 05 on cover, but wavelets/Hough/SIFT match Lab 06 Tasks. Lab 7: transformations, calibration and COLMAP. Lab 8: manual uses Faster R-CNN; task says R-CNN and excludes BCCD. Original R-CNN and Fast R-CNN are distinct; use the appropriate implementation.
## Scenario selection
- Uniform intensity: Otsu/global. Uneven lighting: adaptive. Distinct color: HSV. Connected similar region: region growing. Touching objects: watershed. Multiple colors: K-means. Boundaries: Canny/Sobel.
- Texture/materials: LBP, local texture energy/contrast; shape: HOG.
- Lines/screens/lanes: Hough lines. Coins: Hough circles. Textured reference matching/panorama: SIFT + RANSAC. Sensor spikes: wavelet residual.
- Planar perspective correction: homography. Lens distortion: calibration + undistort. 3D reconstruction: COLMAP.
- High accuracy region-based detection: Faster R-CNN; low latency: YOLO; lightweight CPU: SSD-MobileNet; hard background imbalance: RetinaNet.
- Webcam and real images require user inputs. No model weights or external datasets are bundled.
- Task 5 segmentation parameters must be justified by actual outputs; demo choices are not universal.
## Verification
All Python files parsed successfully. 20 new classical scripts completed smoke tests on bundled synthetic images in a noninteractive environment. Wavelets (PyWavelets absent), Selective Search (contrib unavailable), deep models (weights/runtime), actual checkerboard calibration, webcam branches and COLMAP were not executed. Fast R-CNN is an architectural forward demo, not a trained detector. Original-style R-CNN uses frozen CNN features instead of paper-exact fine-tuning. Lab 5 active contours and deep segmentation are not implemented because the task sheet requests classical OpenCV/NumPy methods only.
