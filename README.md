# EXP-12--PROJECT-Face-Detection-with-Haar-Cascades
## Name: Renick Fabian Rajesh
## Reg No: 212224230227
## Aim

To write a Python program using OpenCV to perform the following image manipulations:  
i) Extract ROI from an image.  
ii) Perform face detection using Haar Cascades in static images.  
iii) Perform eye detection in images.  
iv) Perform face detection with label in real-time video from webcam.

## Software Required

- Anaconda - Python 3.7 or above  
- OpenCV library (`opencv-python`)  
- Matplotlib library (`matplotlib`)  
- Jupyter Notebook or any Python IDE (e.g., VS Code, PyCharm)

## Program: 

```
import cv2
import numpy as np
import matplotlib.pyplot as plt
# Step 1: Read the image and convert the image into RGB
image = cv2.imread('dp.jpg')  # Keep dp.jpg in the notebook's working folder
if image is None:
    raise FileNotFoundError("Could not find 'dp.jpg'. Place dp.jpg in the notebook's working folder or update the path.")
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
# Step 2: Display the original image
plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis('on')
plt.show()

```
<img width="372" height="407" alt="image" src="https://github.com/user-attachments/assets/f7ade106-47ef-4bd8-9fd7-28b5b971d485" />

```

# Step 4: Set the pixels to display the ROI (Region of Interest)
# Define the coordinates for the Region of Interest (ROI)
# (startY:endY, startX:endX)
roi = image[100:420, 200:550]  # ROI coordinates (adjust as needed)

# Create a blank mask of the same size as the original image
mask = np.zeros_like(image)

# Place the ROI on the mask
mask[100:420, 200:550] = roi
# Step 5: Perform bitwise conjunction of the two arrays using bitwise_and
segmented_roi = cv2.bitwise_and(image, mask)
# Step 6: Display the segmented ROI from the image
segmented_roi_rgb = cv2.cvtColor(segmented_roi, cv2.COLOR_BGR2RGB)
plt.imshow(segmented_roi_rgb)
plt.title("Segmented ROI")
plt.axis('off')
plt.show()

```

<img width="305" height="387" alt="image" src="https://github.com/user-attachments/assets/8b963020-cc96-4086-aabc-e832651bea6e" />

```

II) Handwriting Detection in an Image
import cv2
import numpy as np
import matplotlib.pyplot as plt
# Step 1: Read the image and convert it to RGB for displaying
image = cv2.imread('dp.jpg')  # Place dp.jpg in the notebook's working folder
if image is None:
    raise FileNotFoundError("Could not find 'dp.jpg'. Place dp.jpg in the notebook's working folder or update the path.")
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # Convert BGR to RGB
# Original Image
plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis('off')

```

<img width="532" height="412" alt="image" src="https://github.com/user-attachments/assets/595b9afd-60fa-4adb-9afe-52dd014eea65" />

```

# Step 2: Convert the image to grayscale
gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)  # Convert to grayscale

# Step 3: Apply Gaussian blur to reduce noise
blurred_image = cv2.GaussianBlur(gray_image, (5, 5), 0)  # Apply Gaussian blur (5x5 kernel)
# Step 5: Use Canny edge detector to find edges
edges = cv2.Canny(blurred_image, 50, 150)  # Detect edges using Canny (thresholds 50 and 150)
# Canny Edge Detection
plt.imshow(edges, cmap='gray')
plt.title("Canny Edge Detection")
plt.axis('off')

```

<img width="515" height="413" alt="image" src="https://github.com/user-attachments/assets/5532f0e1-1ced-4f14-b3f6-d0d86a0e3d98" />

```

# Step 6: Find contours in the edged image
contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
# Step 7: Filter contours based on area and draw bounding boxes
result_image = image.copy()  # Create a copy of the original image to draw bounding boxes
for contour in contours:
    if cv2.contourArea(contour) > 50:  # Filter out small areas
        x, y, w, h = cv2.boundingRect(contour)  # Get the bounding box for the contour
        cv2.rectangle(result_image, (x, y), (x + w, y + h), (0, 255, 0), 2)  # Draw the rectangle
# Handwriting Detection Result
plt.imshow(cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB))
plt.title("Handwriting Detection")
plt.axis('off')

```

<img width="515" height="410" alt="image" src="https://github.com/user-attachments/assets/3f909ea7-98b6-4bb0-acfc-157b09800d5a" />

```

III) Object Detection with Labels in an Image using MobileNet-SSD
import cv2
import numpy as np
import matplotlib.pyplot as plt
Step 1: Download the MobileNet-SSD Caffe model files if they are not already present.
from pathlib import Path
from urllib.request import urlretrieve

model_dir = Path.cwd()
config_file = model_dir / 'deploy.prototxt'
weights = model_dir / 'mobilenet_iter_73000.caffemodel'

model_files = {
    config_file: 'https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/deploy.prototxt',
    weights: 'https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/mobilenet_iter_73000.caffemodel',
}

for model_path, model_url in model_files.items():
    if not model_path.is_file():
        print(f'Downloading {model_path.name}...')
        urlretrieve(model_url, model_path)
# Step 2: Load the pretrained MobileNet-SSD Caffe model
if not hasattr(cv2, "dnn") or not hasattr(cv2.dnn, "readNetFromCaffe"):
    raise ImportError("Your OpenCV installation does not include cv2.dnn.readNetFromCaffe. Run the OpenCV setup cell at the top, restart the kernel, and run all cells again.")
if not config_file.is_file() or not weights.is_file():
    raise FileNotFoundError("MobileNet-SSD model files are missing. Run the model-download cell again and check your internet connection.")
net = cv2.dnn.readNetFromCaffe(str(config_file), str(weights))
print("MobileNet-SSD model loaded successfully!")
# Step 4: Create a class label and print the same
class_labels = {0: 'background', 1: 'aeroplane', 2: 'bicycle', 3: 'bird', 4: 'boat',
                5: 'bottle', 6: 'bus', 7: 'car', 8: 'cat', 9: 'chair', 10: 'cow', 11: 'diningtable',
                12: 'dog', 13: 'horse', 14: 'motorbike', 15: 'person', 16: 'pottedplant', 17: 'sheep',
                18: 'sofa', 19: 'train', 20: 'tvmonitor'}
# Step 5: Read the image
# Try the Images folder first, then the notebook's working folder.
image_path = 'Images/dp.jpg'
image = cv2.imread(image_path)
if image is None:
    image_path = 'dp.jpg'
    image = cv2.imread(image_path)
if image is None:
    raise FileNotFoundError("Could not find the input image. Place it at 'Images/dp.jpg' or 'dp.jpg'.")
(h, w) = image.shape[:2]
# Convert image to RGB for displaying with Matplotlib
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
# Create a blob for DNN processing
blob = cv2.dnn.blobFromImage(image, 0.007843, (300, 300), 127.5)
# Step 6: Set the model and threshold to 0.5
net.setInput(blob)
detections = net.forward()
# Step 7: Flatten the index, confidence
for i in range(detections.shape[2]):
    confidence = detections[0, 0, i, 2]

    if confidence > 0.5:  # Confidence threshold
        index = int(detections[0, 0, i, 1])  # Get class index
        label = class_labels[index]  # Get label name
        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
        (startX, startY, endX, endY) = box.astype("int")
# Step 8: Draw rectangles and labels on the image
        cv2.rectangle(image_rgb, (startX, startY), (endX, endY), (0, 255, 0), 2)
        cv2.putText(image_rgb, label, (startX, startY - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
# Step 9: Display the image using Matplotlib
plt.imshow(image_rgb)
plt.title("Object Detection with MobileNet-SSD")
plt.axis("off")
plt.show()

```

<img width="355" height="388" alt="image" src="https://github.com/user-attachments/assets/8e75475b-65c2-4d66-9fe9-7b902619666e" />

## Result:

The MobileNet-SSD model was successfully loaded and used to perform object detection on the input image. The experiment demonstrated the identification and localization of objects using bounding boxes and confidence scores.





