# USAGE

# import the necessary packages
import numpy as np
import argparse
import imutils
import time
import cv2

from imutils.video import VideoStream
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array
from ultralytics import YOLO

# Blur detection
def is_blurry(image, threshold=100):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    score = cv2.Laplacian(gray, cv2.CV_64F).var()
    return score, score < threshold

def detect_and_predict_document(frame, yolo, documentQualityNet, conf_threshold=0.5):
  
# initialize our list of documents, their corresponding locations,the list of predictions, blur score, blur flags
   documents = []
   locs = []
   preds = []
   blur_scores = []
   blur_flags = []
    
# grab frame dimensions
   (h, w) = frame.shape[:2]

# run YOLOv8 inference on the frame
   results = yolo(frame)

# loop over the detections
   for result in results:
       boxes = result.boxes

# confidence score
       for box in boxes:
           confidence = float(box.conf[0])
           
# class id of detected object
           class_id = int(box.cls[0])

# keep only document class (assuming class 0 = document)
           if class_id != 0:
                continue

# filter weak detections
           if confidence < conf_threshold:
                continue

           x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype("int")

# ensure bounding boxes fall within frame dimensions
           startX = max(0, x1)
           startY = max(0, y1)
           endX = min(w - 1, x2)
           endY = min(h - 1, y2)

          # extract the detected document ROI
           document = frame[startY:endY, startX:endX]
               
# skip invalid crops
           if document is None or document.size == 0:
               continue
               
# check blur
           blur_score, blurry = is_blurry(document, threshold=50)

# convert BGR to RGB, resize, and preprocess
           document = cv2.cvtColor(document, cv2.COLOR_BGR2RGB)
           document = cv2.resize(document, (224, 224))
           document = img_to_array(document)
           document = preprocess_input(document)

# add the document and bounding box to their respective lists
           documents.append(document)
           locs.append((startX, startY, endX, endY))
           blur_scores.append(blur_score)
           blur_flags.append(blurry)

# only make predictions if at least one document was detected
   if len(documents) > 0:
       documents = np.array(documents, dtype="float32")
       preds = documentQualityNet.predict(documents, batch_size=32)

# return the document locations and their corresponding predictions
   return (locs, preds, blur_scores, blur_flags)

   

# ------------------------------
# construct the argument parser and parse the arguments
# ------------------------------
ap = argparse.ArgumentParser()
ap.add_argument("-y", "--yolo", type=str,
    default=r"E:\AI Course\Week - 11 - Deep Learning\Document Quality Assessment System - Project\runs\detect\train-2\weights\best.pt",
    help="path to trained YOLOv8 document detector model")
ap.add_argument("-m", "--model", type=str,
    default=r"E:\AI Course\Week - 11 - Deep Learning\Document Quality Assessment System - Project\document_quality_detector.model",
    help="path to trained document quality classifier model")
ap.add_argument("-c", "--confidence", type=float, default=0.5,
    help="minimum probability to filter weak detections")
args = vars(ap.parse_args())

# load our serialized document detector model from disk

print("[INFO] loading YOLOv8 document detector model...")
yolo = YOLO(args["yolo"])

# load the document quality detector model from disk
print("[INFO] loading document quality classifier model...")
documentQualityNet = load_model(args["model"])

clear_count = 0
REQUIRED_CLEAR_FRAMES = 5

# initialize the video stream and allow the camera sensor to warm up
print("[INFO] starting video stream...")
vs = VideoStream(src=0).start()
time.sleep(2.0)

# loop over the frames from the video stream
while True:
    # grab the frame from the threaded video stream and resize it to have a maximum width of 800 pixels
    frame = vs.read()
    frame = imutils.resize(frame, width=800)

    # detect documents in the frame and determine if they are valid or not
    (locs, preds, blur_scores, blur_flags) = detect_and_predict_document(frame, yolo, documentQualityNet, args["confidence"])

    if len(locs) == 0:
        clear_count = 0
        
    # loop over the detected document locations and their corresponding locations
    for (box, pred,blur_score, blurry) in zip(locs, preds,blur_scores,blur_flags):
        # unpack the bounding box and predictions
        (startX, startY, endX, endY) = box
        print("Prediction:", pred, "Blur score",blur_score)
        
        (clear, notClear) = pred

        # determine the class label and color we'll use to draw the bounding box and text
        if clear > notClear and blur_score > 35:
            clear_count += 1
        else:
            clear_count = 0

        if clear_count >= REQUIRED_CLEAR_FRAMES:
            label = "Clear: Valid Document"
            color = (0, 255, 0) #green
        else:
            label = "Hold Steady/ Not Clear Document"
            color = (0, 0, 255) #red
        
        # display the label and bounding box rectangle on the output frame
        cv2.putText(frame, label, (startX, startY - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)
        cv2.rectangle(frame, (startX, startY), (endX, endY), color, 2)

    # show the output frame
    cv2.imshow("Document Detected", frame)
    key = cv2.waitKey(1) & 0xFF

    # if the `q` key was pressed, break from the loop
    if key == ord("q"):
        break

# do a bit of cleanup
cv2.destroyAllWindows()

vs.stop()
