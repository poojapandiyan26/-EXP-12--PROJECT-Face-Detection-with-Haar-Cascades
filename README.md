# EXP-12 – PROJECT: IMAGE PROCESSING AND OBJECT DETECTION
## DEVELOPED BY
## Name: POOJA SRI P  
## Register Number: 212224230197  


## Aim

To implement image processing techniques using OpenCV and Python, including ROI Segmentation, Handwriting Detection, and Object Detection using the MobileNet-SSD model.

## Software Used

1. Anaconda – Python 3.7
2. Jupyter Notebook / VS Code
3. OpenCV (cv2)
4. NumPy
5. Matplotlib
6. MobileNet-SSD Pretrained Model

## Experiments Performed

1. ROI Segmentation in an Image using Bitwise AND.
2. Handwriting Detection in an Image.
3. Object Detection with Labels in an Image using MobileNet-SSD.

---

## I) ROI Segmentation in an Image using Bitwise AND

### Aim

To perform Region of Interest (ROI) segmentation in an image using the bitwise AND operation in OpenCV.

### Algorithm

**Step 1:** Import the required libraries: OpenCV, NumPy, and Matplotlib.

**Step 2:** Read the input image and convert it from BGR to RGB format.

**Step 3:** Display the original image.

**Step 4:** Define the Region of Interest (ROI) using suitable coordinates.

**Step 5:** Create a blank mask with the same size as the original image and place the ROI on the mask.

**Step 6:** Apply the bitwise AND operation between the original image and the mask.

**Step 7:** Display the segmented ROI image.

### Program

```python
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Read the image and convert the image into RGB
image = cv2.imread('pic.jpeg')
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Step 2: Display the original image
plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis('on')
plt.show()

# Step 3: Define the Region of Interest
roi = image[100:420, 200:550]

# Create a blank mask
mask = np.zeros_like(image)

# Place the ROI on the mask
mask[100:420, 200:550] = roi

# Step 4: Perform bitwise AND operation
segmented_roi = cv2.bitwise_and(image, mask)

# Step 5: Display the segmented ROI
segmented_roi_rgb = cv2.cvtColor(segmented_roi, cv2.COLOR_BGR2RGB)

plt.imshow(segmented_roi_rgb)
plt.title("Segmented ROI")
plt.axis('off')
plt.show()
```

### Output

- Original Image: 
<img width="737" height="558" alt="image" src="https://github.com/user-attachments/assets/f9bf3ab4-41fc-4a4f-94a6-e7262f984238" />

- Segmented ROI: Only the selected region of the image is visible, while the remaining region becomes black.
<img width="572" height="717" alt="image" src="https://github.com/user-attachments/assets/64aa43c1-bc9a-47b0-8181-fffee8f7f5c7" />


### Applications

1. Image segmentation.
2. Object detection.
3. Medical image processing.
4. Face and object recognition.

---

## II) Handwriting Detection in an Image

### Aim

To detect handwriting in an image using OpenCV image processing techniques.

### Algorithm

**Step 1:** Import the required libraries and read the input image.

**Step 2:** Convert the input image into RGB format for displaying.

**Step 3:** Convert the image into grayscale.

**Step 4:** Apply Gaussian Blur to reduce unwanted noise.

**Step 5:** Apply the Canny Edge Detection algorithm to identify edges.

**Step 6:** Find contours in the detected edge image.

**Step 7:** Filter the contours based on their area and calculate bounding boxes.

**Step 8:** Draw rectangular boxes around the detected handwriting regions.

**Step 9:** Display the final handwriting detection result.

### Program

```python
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Read the image
image = cv2.imread('scr.jpg')

# Convert BGR to RGB
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Display original image
plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis('off')
plt.show()

# Step 2: Convert the image to grayscale
gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Step 3: Apply Gaussian Blur
blurred_image = cv2.GaussianBlur(gray_image, (5, 5), 0)

# Step 4: Apply Canny Edge Detection
edges = cv2.Canny(blurred_image, 50, 150)

# Display Canny Edge Detection
plt.imshow(edges, cmap='gray')
plt.title("Canny Edge Detection")
plt.axis('off')
plt.show()

# Step 5: Find contours
contours, _ = cv2.findContours(
    edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
)

# Step 6: Draw bounding boxes
result_image = image.copy()

for contour in contours:
    if cv2.contourArea(contour) > 50:
        x, y, w, h = cv2.boundingRect(contour)
        cv2.rectangle(
            result_image,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

# Step 7: Display handwriting detection result
plt.imshow(cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB))
plt.title("Handwriting Detection")
plt.axis('off')
plt.show()
```

### Output

- Original Image

<img width="732" height="552" alt="image" src="https://github.com/user-attachments/assets/6bdae590-74e6-48cc-8226-32da122b8fed" />

- Canny Edge Detection:
<img width="666" height="533" alt="image" src="https://github.com/user-attachments/assets/13d7dfab-1111-4e29-a476-a11dd03c59a6" />

- Handwriting Detection: 
<img width="703" height="542" alt="image" src="https://github.com/user-attachments/assets/12909aeb-c498-4201-add0-7337b54fad55" />


### Applications

1. Handwritten document analysis.
2. Digital document processing.
3. Text recognition systems.
4. Signature detection.
5. Document digitization.

---

## III) Object Detection with Labels in an Image using MobileNet-SSD

### Aim

To detect objects in an image and display their corresponding labels using the pretrained MobileNet-SSD model in OpenCV.

### Algorithm

**Step 1:** Download and configure the MobileNet-SSD model files.

**Step 2:** Import the required libraries and load the configuration and weights files.

**Step 3:** Load the pretrained MobileNet-SSD model using OpenCV DNN.

**Step 4:** Create class labels for the objects.

**Step 5:** Read the input image and obtain its height and width.

**Step 6:** Convert the image into a blob using `cv2.dnn.blobFromImage()`.

**Step 7:** Set the input to the neural network and perform forward propagation.

**Step 8:** Extract the confidence score and class index for each detected object.

**Step 9:** Draw bounding boxes and display the corresponding object labels.

**Step 10:** Display the final object detection result.

### Model Files Required

- `deploy.prototxt`
- `mobilenet_iter_73000.caffemodel`

### Program

```python
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Set configuration and weights files
config_file = 'deploy.prototxt'
weights = 'mobilenet_iter_73000.caffemodel'

# Step 2: Load pretrained MobileNet-SSD model
net = cv2.dnn.readNetFromCaffe(config_file, weights)

# Step 3: Create class labels
class_labels = {
    0: 'background', 1: 'aeroplane', 2: 'bicycle',
    3: 'bird', 4: 'boat', 5: 'bottle', 6: 'bus',
    7: 'car', 8: 'cat', 9: 'chair', 10: 'cow',
    11: 'diningtable', 12: 'dog', 13: 'horse',
    14: 'motorbike', 15: 'person', 16: 'pottedplant',
    17: 'sheep', 18: 'sofa', 19: 'train', 20: 'tvmonitor'
}

# Step 4: Read the input image
image = cv2.imread('bottle.jpeg')
(h, w) = image.shape[:2]

# Convert image to RGB
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Step 5: Create a blob for DNN processing
blob = cv2.dnn.blobFromImage(
    image, 0.007843, (300, 300), 127.5
)

# Step 6: Set input and perform detection
net.setInput(blob)
detections = net.forward()

# Step 7: Process detected objects
for i in range(detections.shape[2]):

    confidence = detections[0, 0, i, 2]

    if confidence > 0.5:

        index = int(detections[0, 0, i, 1])
        label = class_labels[index]

        box = detections[0, 0, i, 3:7] * np.array(
            [w, h, w, h]
        )

        (startX, startY, endX, endY) = box.astype("int")

        # Draw rectangle and label
        cv2.rectangle(
            image_rgb,
            (startX, startY),
            (endX, endY),
            (0, 255, 0),
            2
        )

        cv2.putText(
            image_rgb,
            label,
            (startX, startY - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 0, 0),
            2
        )

# Step 8: Display object detection result
plt.imshow(image_rgb)
plt.title("Object Detection with MobileNet-SSD")
plt.axis("off")
plt.show()
```

### Output
<img width="825" height="947" alt="image" src="https://github.com/user-attachments/assets/a2dc5c8c-e726-4d29-af85-f9c4253b944d" />


### Applications

1. Autonomous vehicles.
2. Surveillance systems.
3. Object recognition.
4. Smart security systems.
5. Real-time object tracking.

---

## Advantages

1. OpenCV provides efficient image processing techniques.
2. ROI segmentation helps process selected image regions.
3. Canny Edge Detection identifies important image boundaries.
4. Gaussian Blur reduces unwanted image noise.
5. MobileNet-SSD provides pretrained object detection.
6. Bounding boxes help identify detected objects clearly.

## Result

Thus, ROI Segmentation using Bitwise AND, Handwriting Detection, and Object Detection using MobileNet-SSD were implemented successfully using Python and OpenCV.
