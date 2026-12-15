# Multi-Modal-Deep-Learning-System-for-Suspicious-Person-Detection
The proposed system uses deep learning and image processing techniques to identify suspicious persons and extract their physical attributes from CCTV videos.


The system takes CCTV footage as input. YOLOv8 detects persons in the video. Intent score is calculated using gaze, proximity of the person, and hidden face flag to identify suspicious activity. Based on the score, the system either continues monitoring or detects the attributes and generates an alert. 


Swin2SR improves the image quality to support better attribute extraction. K-Means clustering is used to identify the colour of the person's attire. ResNet-18 is used to identify footwear brands and colours. Calibration and pixel height measurements are used to estimate the person's real-world height.

