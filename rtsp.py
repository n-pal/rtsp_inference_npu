#
import numpy as np
import os
import urllib.request
import argparse
import sys
import math
from asnn.api import asnn
from asnn.types import *
import cv2 as cv
import time
import threading
import queue

GRID0 = 20
GRID1 = 40
GRID2 = 80
LISTSIZE = 65
SPAN = 1
NUM_CLS = 1
MAX_BOXES = 500
OBJ_THRESH = 0.4
NMS_THRESH = 0.5
mean = [0, 0, 0]
var = [255]

os.environ["QT_QPA_PLATFORM"] = "xcb"

constant_martix = np.array([[0,  1,  2,  3,
                             4,  5,  6,  7,
                             8,  9,  10, 11,
                             12, 13, 14, 15]]).T

CLASSES = ("Person",)

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def softmax(x, axis=0):
    x = np.exp(x)
    return x / x.sum(axis=axis, keepdims=True)

def process(input):
    grid_h, grid_w = map(int, input.shape[0:2])
    
    box_class_probs = sigmoid(input[..., :NUM_CLS])

    box_0 = softmax(input[..., NUM_CLS: NUM_CLS + 16], -1)
    box_1 = softmax(input[..., NUM_CLS + 16:NUM_CLS + 32], -1)
    box_2 = softmax(input[..., NUM_CLS + 32:NUM_CLS + 48], -1)
    box_3 = softmax(input[..., NUM_CLS + 48:NUM_CLS + 64], -1)
    
    result = np.zeros((grid_h, grid_w, 1, 4))
    result[..., 0] = np.dot(box_0, constant_martix)[..., 0]
    result[..., 1] = np.dot(box_1, constant_martix)[..., 0]
    result[..., 2] = np.dot(box_2, constant_martix)[..., 0]
    result[..., 3] = np.dot(box_3, constant_martix)[..., 0]

    col = np.tile(np.arange(0, grid_w), grid_w).reshape(-1, grid_w)
    row = np.tile(np.arange(0, grid_h).reshape(-1, 1), grid_h)

    col = col.reshape(grid_h, grid_w, 1, 1)
    row = row.reshape(grid_h, grid_w, 1, 1)
    grid = np.concatenate((col, row), axis=-1)

    result[..., 0:2] = (0.5 - result[..., 0:2] + grid) / (grid_w, grid_h)
    result[..., 2:4] = (0.5 + result[..., 2:4] + grid) / (grid_w, grid_h)

    return result, box_class_probs

def filter_boxes(boxes, box_class_probs):
    box_classes = np.argmax(box_class_probs, axis=-1)
    box_class_scores = np.max(box_class_probs, axis=-1)
    pos = np.where(box_class_scores >= OBJ_THRESH)

    boxes = boxes[pos]
    classes = box_classes[pos]
    scores = box_class_scores[pos]

    return boxes, classes, scores

def nms_boxes(boxes, scores):
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]

    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)

        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w1 = np.maximum(0.0, xx2 - xx1 + 0.00001)
        h1 = np.maximum(0.0, yy2 - yy1 + 0.00001)
        inter = w1 * h1

        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        inds = np.where(ovr <= NMS_THRESH)[0]
        order = order[inds + 1]
    keep = np.array(keep)
    return keep

def yolov3_post_process(input_data):
    boxes, classes, scores = [], [], []
    for i in range(3):
        result, confidence = process(input_data[i])
        b, c, s = filter_boxes(result, confidence)
        boxes.append(b)
        classes.append(c)
        scores.append(s)

    boxes = np.concatenate(boxes)
    classes = np.concatenate(classes)
    scores = np.concatenate(scores)

    nboxes, nclasses, nscores = [], [], []
    for c in set(classes):
        inds = np.where(classes == c)
        b = boxes[inds]
        c = classes[inds]
        s = scores[inds]

        keep = nms_boxes(b, s)

        nboxes.append(b[keep])
        nclasses.append(c[keep])
        nscores.append(s[keep])

    if not nclasses and not nscores:
        return None, None, None

    boxes = np.concatenate(nboxes)
    classes = np.concatenate(nclasses)
    scores = np.concatenate(nscores)

    return boxes, scores, classes

def draw(image, boxes, scores, classes):
    for box, score, cl in zip(boxes, scores, classes):
        x1, y1, x2, y2 = box
        print('class: {}, score: {}'.format(CLASSES[cl], score))
        print('box coordinate left,top,right,down: [{}, {}, {}, {}]'.format(x1, y1, x2, y2))
        x1 *= image.shape[1]
        y1 *= image.shape[0]
        x2 *= image.shape[1]
        y2 *= image.shape[0]
        left = max(0, np.floor(x1 + 0.5).astype(int))
        top = max(0, np.floor(y1 + 0.5).astype(int))
        right = min(image.shape[1], np.floor(x2 + 0.5).astype(int))
        bottom = min(image.shape[0], np.floor(y2 + 0.5).astype(int))

        cv.rectangle(image, (left, top), (right, bottom), (255, 0, 0), 2)
        cv.putText(image, '{0} {1:.2f}'.format(CLASSES[cl], score),
                   (left, top - 6),
                   cv.FONT_HERSHEY_SIMPLEX,
                   0.6, (0, 0, 255), 2)

# Frame capture thread
frame_queue = queue.Queue(maxsize=1)

def capture_frames(cap_type, cap_num):
    if cap_type == "usb":
        cap = cv.VideoCapture(int(cap_num), cv.CAP_V4L2)
        cap.set(cv.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv.CAP_PROP_FRAME_HEIGHT, 480)
    elif cap_type == "rtsp":
        rtsp_url = f"{cap_num}?tcp&buffer_size=0&fflags=nobuffer&flags=low_delay"
        cap = cv.VideoCapture(rtsp_url, cv.CAP_FFMPEG)
        cap.set(cv.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv.CAP_PROP_FPS, 15)
        cap.set(cv.CAP_PROP_BUFFERSIZE, 1)
    elif cap_type == "mipi":
        pipeline = f"v4l2src device=/dev/video{cap_num} io-mode=dmabuf ! video/x-raw,format=NV12,width=1920,height=1080,framerate=30/1 ! queue ! videoconvert ! appsink"
        cap = cv.VideoCapture(pipeline, cv.CAP_GSTREAMER)
    else:
        sys.exit(f'Unsupport camera type \'{cap_type}\' !!!')

    while cap.isOpened():
        # Skip frames to reduce buffer
        for _ in range(5):
            cap.grab()
        ret, frame = cap.read()
        if ret:
            try:
                frame_queue.put_nowait(frame)
            except queue.Full:
                pass  # Skip if queue is full
    cap.release()

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", help="Path to C static library file")
    parser.add_argument("--model", help="Path to nbg file")
    parser.add_argument("--type", help="the type for video device")
    parser.add_argument("--device", help="the number for video device")
    parser.add_argument("--level", help="Information printer level: 0/1/2")

    args = parser.parse_args()
    
    if args.model:
        if not os.path.exists(args.model):
            sys.exit(f'Model \'{args.model}\' not exist')
        model = args.model
    else:
        sys.exit("NBG file not found !!! Please use format: --model")
    if args.device:
        cap_num = args.device
    else:
        sys.exit("video device not found !!! Please use format :--device ")
    if args.type:
        cap_type = args.type
    else:
        sys.exit("video device not found !!! Please use format :--type ")
    if args.library:
        if not os.path.exists(args.library):
            sys.exit(f'C static library \'{args.library}\' not exist')
        library = args.library
    else:
        sys.exit("C static library not found !!! Please use format: --library")
    if args.level in ['1', '2']:
        level = int(args.level)
    else:
        level = 0
    
    yolov3 = asnn('Electron')
    print(f' |---+ ASNN Version: {yolov3.get_nn_version()} +---| ')

    print('Start init neural network ...')
    yolov3.nn_init(library=library, model=model, level=level)
    print('Done.')
    
    # Start capture thread
    capture_thread = threading.Thread(target=capture_frames, args=(cap_type, cap_num), daemon=True)
    capture_thread.start()

    # Create display window
    cv.namedWindow("capture", cv.WINDOW_NORMAL)
    cv.resizeWindow("capture", 640, 480)

    # FPS tracking
    frame_count = 0
    start_time = time.time()

    while True:
        try:
            orig_img = frame_queue.get(timeout=1)
        except queue.Empty:
            continue

        start = time.time()
        img = cv.resize(orig_img, (640, 640)).astype(np.float32)
        img[:, :, 0] = img[:, :, 0] - mean[0]
        img[:, :, 1] = img[:, :, 1] - mean[1]
        img[:, :, 2] = img[:, :, 2] - mean[2]
        img = img / var[0]
    
        img = img.transpose(2, 0, 1)
        
        cv_img = [img]
        
        data = yolov3.nn_inference(cv_img, platform='ONNX', reorder='2 1 0', output_tensor=3, output_format=output_format.OUT_FORMAT_FLOAT32)
        
        input0_data = data[2]
        input1_data = data[1]
        input2_data = data[0]

        input0_data = input0_data.reshape(SPAN, LISTSIZE, GRID0, GRID0)
        input1_data = input1_data.reshape(SPAN, LISTSIZE, GRID1, GRID1)
        input2_data = input2_data.reshape(SPAN, LISTSIZE, GRID2, GRID2)
        
        input_data = [
            np.transpose(input0_data, (2, 3, 0, 1)),
            np.transpose(input1_data, (2, 3, 0, 1)),
            np.transpose(input2_data, (2, 3, 0, 1))
        ]

        boxes, scores, classes = yolov3_post_process(input_data)

        if boxes is not None:
            draw(orig_img, boxes, scores, classes)

        cv.imshow("capture", orig_img)
        end = time.time()
        
        # Log FPS every 30 frames
        frame_count += 1
        if frame_count % 30 == 0:
            elapsed = time.time() - start_time
            print(f"FPS: {frame_count / elapsed:.2f}, Inference time: {end - start:.3f}s")
            frame_count = 0
            start_time = time.time()

        if cv.waitKey(1) & 0xFF == ord('q'):
            break
    
    cv.destroyAllWindows()
