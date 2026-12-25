# PPE Detection with RF-DETR

Detects personal protective equipment (PPE) in an image using an RF-DETR Medium model and draws the results with Supervision.


<img width="736" height="1308" alt="image" src="https://github.com/user-attachments/assets/2d1c72df-e36e-4cfb-a0ec-dce0784608d4" />



## Requirements

```bash
pip install opencv-python rfdetr supervision
```

You also need:
- `weights.pt`: your trained RF-DETR weights
- `dude.jpg`: the input image

## Code

```python
import cv2 as cv
from rfdetr import RFDETRMedium
import supervision as sv

model = RFDETRMedium(pretrain_weights=r'weights.pt')

CUSTOM_CLASSES = {
    1: "boots",
    2: "construction_vest",
    3: "3",
    4: "gloves",
    5: "googles",
    6: "helmet",
    7: "no_boots",
    8: "no_gloves",
    9: "no_googles",
    10: "no_helmet",
    11: "no_construction_vest",
    12: "Person",
}

image = cv.imread(r'dude.jpg')
frame_rgb = cv.cvtColor(image, cv.COLOR_BGR2RGB)

detections = model.predict(frame_rgb, threshold=0.5)

labels = [
    f'{CUSTOM_CLASSES.get(int(class_id), class_id)} {conf:.2f}'
    for class_id, conf in zip(detections.class_id, detections.confidence)
]

annotated = sv.BoxCornerAnnotator().annotate(frame_rgb.copy(), detections)
annotated = sv.LabelAnnotator(smart_position=True).annotate(annotated, detections, labels)

cv.imshow('PPE Detection', cv.cvtColor(annotated, cv.COLOR_RGB2BGR))
cv.waitKey(0)
cv.destroyAllWindows()
```

## How It Works

1. Load the RF-DETR Medium model with your custom weights.
2. Read the image with OpenCV and convert BGR to RGB.
3. Run `model.predict()` with a 0.5 confidence threshold.
4. Map each class ID to a name from `CUSTOM_CLASSES` and build labels with confidence scores.
5. Draw corner boxes and labels on the image.
6. Show the result in a window. Press any key to close it.

## Classes

| ID | Class | ID | Class |
|----|-------|----|-------|
| 1 | boots | 7 | no_boots |
| 2 | construction_vest | 8 | no_gloves |
| 3 | 3 | 9 | no_googles |
| 4 | gloves | 10 | no_helmet |
| 5 | googles | 11 | no_construction_vest |
| 6 | helmet | 12 | Person |

---
