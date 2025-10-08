import os
import cv2
import math
import time
import json
import torch
import sqlite3
import datetime
import traceback
import numpy as np
from collections import defaultdict
from shapely.geometry import Polygon
from yolox.data.data_augment import ValTransform
from yolox.exp import get_exp
from yolox.utils import fuse_model, get_model_info, postprocess, vis
from bytetracker.byte_tracker import BYTETracker 

#from utils.db import is_point_in_trapezoid, calcIntersectionArea, drawText, draw_skeleton_connection
from utils.yolox_predictor import Predictor

import datetime
from deepface import DeepFace
from collections import deque, Counter

# Video paths
output_video_folder = "/home/cv003/program/EmotionAnalysis/EmotionAnalysis_deepface_GPU/insightface/output_video"
video_path = "/home/cv003/program/EmotionAnalysis/EmotionAnalysis/Day4.mp4"
model_engine_location = "/home/cv003/program/YOLOX_test/YOLOX-ATMfraud/model_trt_face_det.engine"
model_config_location = "/home/cv003/program/YOLOX_test/YOLOX-ATMfraud/yolox_voc_s_deepface.py"
model_location = "/home/cv003/program/YOLOX_test/YOLOX-ATMfraud//model_trt_face_det.pth"
cap = cv2.VideoCapture(video_path)
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))

# Output video
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
output_file_path = f"{output_video_folder}/emotion_{datetime.datetime.now().strftime('%d%m%Y_%H%M%S')}.mp4"
output_video = cv2.VideoWriter(output_file_path, fourcc, fps, (1920, 1080))

# Load YOLOX Object Detection Model
exp = get_exp(model_config_location, model_engine_location)
exp.test_conf=0.5
exp.nms = 0.35
model = exp.get_model()
model.cuda()
model.eval()
half = False
legacy = False
# to FP16
if half:
    model.half()
    
trt_file = model_location
assert os.path.exists(
    trt_file
), "TensorRT model is not found!\n Run python3 tools/trt.py first!"
model.head.decode_in_inference = False
decoder = model.head.decode_outputs
CLASS_NAMES = ["Face"]
predictor = Predictor(
    model, exp, CLASS_NAMES, trt_file, decoder,
    "gpu", half, legacy,
)

# ByteTrack Tracker
tracker = BYTETracker(track_thresh=0.5, track_buffer=30, match_thresh=0.8, frame_rate=fps)

# Emotion history buffer (keyed by track_id)
emotion_history = {}
HISTORY_LENGTH = 45

frame_count = 0
start_time = time.time()

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    if frame_count % 1 == 0:
        # Perform face detection using InsightFace
        # Perform Object Detection
        results, img_info = predictor.inference(frame)
        ratio = img_info["ratio"]
        detections = []

        # Perform Object Tracking
        if results[0] is None:
            detections = torch.tensor([[0,0,0,0,0,0]])
        #else:
            #detections = torch.tensor([[x1.item()/ratio,y1.item()/ratio,x2.item()/ratio,y2.item()/ratio,conf1.item()*conf2.item(),cls.item()] for x1,y1,x2,y2,conf1,conf2,cls in results[0]])
        else:
            detections = torch.tensor([[x1.item()/ratio,y1.item()/ratio,x2.item()/ratio,y2.item()/ratio,conf1.item()*conf2.item(),cls.item()] for x1,y1,x2,y2,conf1,conf2,cls in results[0]]) 
        track_info = tracker.update(detections, None)

        # Extract Bounding Boxes, Classes, Track IDs and Confidence from tracking output
        boxes = []
        track_ids = []
        classes = []
        confidence = []     
        for left, top, right, bottom, track_id, cls, conf in track_info:
            boxes.append((left, top, right, bottom))
            classes.append(int(cls))
            track_ids.append(id) 
            confidence.append(conf)
            h = bottom - top
            w = right - left
            aspect_ratio = h / w

            # Use a percentage of width or height as buffer (10% here)
            buffer = int(0.1 * max(w, h)) 

            if aspect_ratio < 0.9 or aspect_ratio > 2.0:
                continue  # Skip side-facing or distorted faces
            
            if conf < 0.3:
                continue
            #if w < 40 or h < 40:
                #continue  # Skip small detections
            
            # Add the dynamic buffer to bounding box
            left = max(int(left) - buffer, 0)
            top = max(int(top) - buffer, 0)
            right = min(int(right) + buffer, frame.shape[1] - 1)
            bottom = min(int(bottom) + buffer, frame.shape[0] - 1)

            # Crop and check
            face_crop = frame[int(top):int(bottom), int(left):int(right)]
            if face_crop.size == 0:
                continue

            try:
                result = DeepFace.analyze(face_crop, actions=['emotion'], enforce_detection=False)
                emotion = result[0]['dominant_emotion']

                # Store emotions based on track_id
                if track_id not in emotion_history:
                    emotion_history[track_id] = deque(maxlen=HISTORY_LENGTH)
                emotion_history[track_id].append(emotion)

                # Only show stable emotion after buffer is filled
                if len(emotion_history[track_id]) == HISTORY_LENGTH:
                    emotion_counts = Counter(emotion_history[track_id])
                    stable_emotion = emotion_counts.most_common(1)[0][0]
                else:
                    stable_emotion = "Analyzing..."

                print(f"Track ID {track_id}: {stable_emotion}")

            except Exception as e:
                stable_emotion = "Unknown"

            # Draw bounding box and emotion label
            text = f"{stable_emotion}"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.9
            font_thickness = 2
            text_size, _ = cv2.getTextSize(text, font, font_scale, font_thickness)

            text_x = int(left)
            text_y = int(top) - 10
            bg_x1 = text_x
            bg_y1 = text_y - text_size[1] - 5
            bg_x2 = text_x + text_size[0] + 10
            bg_y2 = text_y + 5

            cv2.rectangle(frame, (bg_x1, bg_y1), (bg_x2, bg_y2), (255, 255, 255), thickness=-1)
            cv2.rectangle(frame, (int(left), int(top)), (int(right), int(bottom)), (0, 255, 0), 2)
            cv2.putText(frame, stable_emotion, (text_x, text_y), font, font_scale, (0, 0, 255), font_thickness)

        # Output annotated frame
        output_video.write(frame)

        end_time = time.time()
        avg_fps = frame_count / (end_time - start_time)
        print(f"FPS = {avg_fps:.2f}")

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()

end_time = time.time()
avg_fps = frame_count / (end_time - start_time)
print(f"Average FPS = {avg_fps:.2f}")