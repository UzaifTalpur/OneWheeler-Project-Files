"""
yolo_capture_fixed.py
YOLO-based One-Wheeler Detection + Evidence Capture

Changes from previous version:
- Live detection window always shows bounding boxes
- Captured frames always have bbox drawn
- No saves if target class is not detected in that frame
- Optional saving of clean/original (no bbox) frame
"""

import os
import sys
import argparse
import glob
import time
from datetime import datetime

import cv2
import numpy as np
from ultralytics import YOLO

# ----------------------------
# CLI Arguments
# ----------------------------
parser = argparse.ArgumentParser()
parser.add_argument('--model', required=True, help='Path to YOLO model (e.g., best.pt)')
parser.add_argument('--source', required=True, help='Image/video file, folder, camera index (e.g., 0), or picamera0')
parser.add_argument('--thresh', type=float, default=0.5, help='Min confidence threshold (default 0.5)')
parser.add_argument('--resolution', default=None, help='Resolution WxH, e.g., 640x360')
parser.add_argument('--record', action='store_true', help='Record output video')
parser.add_argument('--capture_class', default='One Wheeler', help='Target class name for evidence capture')
parser.add_argument('--capture_max', type=int, default=3, help='Max captures per event (1–5 recommended)')
parser.add_argument('--capture_interval', type=int, default=5, help='Frames between saved images')
parser.add_argument('--capture_cooldown', type=int, default=10, help='Cooldown seconds between events')
parser.add_argument('--save_dir', default='captures', help='Directory for captured images')
parser.add_argument('--save_crop', action='store_true', help='Save cropped bbox images')
parser.add_argument('--save_clean', action='store_true', help='Also save clean (no bbox) version')
parser.add_argument('--device', default=None, help='Inference device: cpu or GPU id')
args = parser.parse_args()

# ----------------------------
# Setup & Load Model
# ----------------------------
if not os.path.exists(args.model):
    print("ERROR: Model not found.")
    sys.exit()

os.makedirs(args.save_dir, exist_ok=True)

if args.device:
    model = YOLO(args.model, device=args.device, task='detect')
else:
    model = YOLO(args.model, task='detect')

labels = model.names
target_class_idxs = [i for i, name in labels.items() if args.capture_class.lower() in name.lower()]
if not target_class_idxs:
    print(f"WARNING: Target class '{args.capture_class}' not found. Known: {labels}")

# ----------------------------
# Source Setup
# ----------------------------
img_ext = ['.jpg', '.jpeg', '.png', '.bmp']
vid_ext = ['.avi', '.mov', '.mp4', '.mkv', '.wmv']

if os.path.isdir(args.source):
    source_type = 'folder'
elif os.path.isfile(args.source):
    _, ext = os.path.splitext(args.source)
    if ext.lower() in img_ext:
        source_type = 'image'
    elif ext.lower() in vid_ext:
        source_type = 'video'
    else:
        print("Unsupported file type.")
        sys.exit()
elif args.source.isdigit():
    source_type = 'usb'
    usb_idx = int(args.source)
elif 'picamera' in args.source:
    source_type = 'picamera'
    picam_idx = int(args.source[8:])
else:
    print("Invalid source.")
    sys.exit()

resize = False
if args.resolution:
    resize = True
    resW, resH = map(int, args.resolution.split('x'))

if args.record:
    if not resize:
        print("Recording requires --resolution.")
        sys.exit()
    recorder = cv2.VideoWriter(
        'output.avi',
        cv2.VideoWriter_fourcc(*'MJPG'),
        30,
        (resW, resH)
    )

if source_type == 'image':
    imgs_list = [args.source]
elif source_type == 'folder':
    imgs_list = [f for f in glob.glob(args.source + '/*') if os.path.splitext(f)[1].lower() in img_ext]
elif source_type in ['video', 'usb']:
    cap = cv2.VideoCapture(args.source if source_type == 'video' else usb_idx)
    if resize:
        cap.set(3, resW)
        cap.set(4, resH)
elif source_type == 'picamera':
    from picamera2 import Picamera2
    cap = Picamera2()
    cap.configure(cap.create_video_configuration(main={"format": 'RGB888', "size": (resW, resH)}))
    cap.start()

bbox_colors = [(164,120,87),(68,148,228),(93,97,209),(178,182,133),(88,159,106),
               (96,202,231),(159,124,168),(169,162,241),(98,118,150),(172,176,184)]

# Capture state
capture_event_active = False
captures_taken = 0
frames_since_last_capture = 0
last_event_time = 0

fps_buffer = []
fps_avg_len = 50
frame_count = 0

print(f"Target capture class indices: {target_class_idxs}")

# ----------------------------
# Main Loop
# ----------------------------
while True:
    t_start = time.perf_counter()

    # Read frame
    if source_type in ['image', 'folder']:
        if frame_count >= len(imgs_list):
            break
        frame = cv2.imread(imgs_list[frame_count])
        frame_count += 1
    elif source_type in ['video', 'usb']:
        ret, frame = cap.read()
        if not ret:
            break
    elif source_type == 'picamera':
        frame = cap.capture_array()

    if resize:
        frame = cv2.resize(frame, (resW, resH))

    clean_frame = frame.copy()  # keep original if --save_clean is set

    # Run inference
    results = model(frame, verbose=False)
    detections = results[0].boxes
    matched_bboxes = []

    # Draw detections
    for det in detections:
        conf = float(det.conf.item())
        cls = int(det.cls.item())
        if conf < args.thresh:
            continue

        xmin, ymin, xmax, ymax = map(int, det.xyxy.cpu().numpy().squeeze())
        color = bbox_colors[cls % len(bbox_colors)]
        cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), color, 2)
        label = f"{labels[cls]}: {conf*100:.1f}%"
        cv2.putText(frame, label, (xmin, ymin-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1, cv2.LINE_AA)

        if cls in target_class_idxs:
            matched_bboxes.append((xmin, ymin, xmax, ymax, conf))

    # Trigger capture
    now = time.time()
    detection_found = bool(matched_bboxes)

    if detection_found and not capture_event_active and (now - last_event_time >= args.capture_cooldown):
        capture_event_active = True
        captures_taken = 0
        frames_since_last_capture = 0
        print(f"[CAPTURE] Started event at {datetime.now().isoformat()}")

    # Capture logic
    if capture_event_active and detection_found:
        if frames_since_last_capture == 0:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            fname_full = os.path.join(args.save_dir, f"full_{ts}_{captures_taken+1}.jpg")
            cv2.imwrite(fname_full, frame)  # with bbox

            if args.save_clean:
                fname_clean = os.path.join(args.save_dir, f"clean_{ts}_{captures_taken+1}.jpg")
                cv2.imwrite(fname_clean, clean_frame)

            if args.save_crop:
                best = max(matched_bboxes, key=lambda x: x[4])
                x1, y1, x2, y2, _ = best
                crop = clean_frame[y1:y2, x1:x2]
                fname_crop = os.path.join(args.save_dir, f"crop_{ts}_{captures_taken+1}.jpg")
                cv2.imwrite(fname_crop, crop)

            captures_taken += 1
            print(f"[CAPTURE] Saved {captures_taken}/{args.capture_max}")

            if captures_taken >= args.capture_max:
                capture_event_active = False
                last_event_time = time.time()
                print(f"[CAPTURE] Event finished. Cooldown {args.capture_cooldown}s.")
            else:
                frames_since_last_capture = 1
        else:
            frames_since_last_capture += 1
            if frames_since_last_capture >= args.capture_interval:
                frames_since_last_capture = 0

    # FPS calculation
    t_stop = time.perf_counter()
    fps = 1.0 / (t_stop - t_start) if (t_stop - t_start) > 0 else 0
    fps_buffer.append(fps)
    if len(fps_buffer) > fps_avg_len:
        fps_buffer.pop(0)
    avg_fps = np.mean(fps_buffer)

    cv2.putText(frame, f"FPS: {avg_fps:.2f}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)
    cv2.imshow("YOLO Detection", frame)

    if args.record:
        recorder.write(frame)

    key = cv2.waitKey(1)
    if key & 0xFF == ord('q'):
        break

# Cleanup
if source_type in ['video', 'usb']:
    cap.release()
if args.record:
    recorder.release()
cv2.destroyAllWindows()
