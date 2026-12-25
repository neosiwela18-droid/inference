import cv2 as cv
from rfdetr import RFDETRMedium
import supervision as sv

model = RFDETRMedium(pretrain_weights= r'weights.pt')
prediction = model.inference()

CUSTOM_CLASSES =  {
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
                    12: 'Person'
                    }

image = cv.imread(r'dude.jpg')
frame_rgb = cv.cvtColor(image, cv.COLOR_BGR2RGB)

detections = prediction.predict(frame_rgb, threshold= 0.5)

label = [f'{CUSTOM_CLASSES.get(int(class_id), class_id)} {conf:.2f}' 
         for class_id, conf in zip(detections.class_id, detections.confidence)]

annotate = sv.BoxCornerAnnotator().annotate(frame_rgb.copy(), detections)
annotate = sv.LabelAnnotator(smart_position=True).annotate(annotate, detections, label)

cv.imshow('', cv.cvtColor(annotate, cv.COLOR_RGB2BGR))
cv.waitKey(0)
cv.destroyAllWindows()
