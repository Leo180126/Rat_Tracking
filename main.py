import cv2
import gradio as gr
import numpy as np
import matplotlib.pyplot as plt
import time

backSub = cv2.createBackgroundSubtractorMOG2(detectShadows=True, history=600, varThreshold=50)


cap = cv2.VideoCapture('4KMicromouse Green Gaint 5.19V Running at 2017 California Micromouse Competition(CAMM) 360p.mp4')
if not cap.isOpened():
  print('Unable to open video ')
  exit(0)

start_time = time.time()
detected_time = None  
old_detected_time = 0

while True:
  ret, frame = cap.read()
  if frame is None:
    break

  fgMask = backSub.apply(frame)

  cv2.rectangle(frame, (10, 2), (100,20), (255,255,255), -1)
  cv2.putText(frame, str(cap.get(cv2.CAP_PROP_POS_FRAMES)), (15, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5 , (0,0,0))

  retval, mask_thresh = cv2.threshold( fgMask, 200, 255, cv2.THRESH_BINARY)
  # set the kernal
  kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
  # Apply erosion
  mask_eroded = cv2.morphologyEx(mask_thresh, cv2.MORPH_OPEN, kernel)
  mask_dilated_eroded = cv2.dilate(mask_eroded, kernel, iterations=2)

  contours, hierarchy = cv2.findContours(mask_dilated_eroded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
  
  # min_contour_area = 300  # Define your minimum area threshold
  # max_contour_area = 2000 
  # filter_contours = [cnt for cnt in filter_contours if cv2.contourArea(cnt) < max_contour_area]
  min_width, max_width = 0, 100
  min_height, max_height = 0, 100
  min_bouder_width, max_bouder_width = 85, 557
  min_bouder_height, max_bouder_height = 1, 374
  filter_contours = []
  for cnt in contours:
    x, y, w, h = cv2.boundingRect(cnt)
    if min_width < w < max_width and min_height < h < max_height and min_bouder_width < x < max_bouder_width and min_bouder_height < y < max_bouder_height:
      filter_contours.append(cnt)


  for i, cnt in enumerate(filter_contours):
    x, y, w, h = cv2.boundingRect(cnt)
    print(f"Contour {i}: x={x}, y={y}, w={w}, h={h} contour area {cv2.contourArea(cnt)}")
    # if 215 < x < 246 and 90 < y < 117:
    #   detected_time = time.time() - start_time
    #   if detected_time - old_detected_time > 0.5:
    #     print(f"🎯 Đã phát hiện vật thể sau {detected_time:.2f} giây kể từ khi bắt đầu xử lý")
    #     print(f"🎯 Đã phát hiện vật thể sau {cap.get(cv2.CAP_PROP_POS_MSEC)} giây theo thời gian video")
    #   old_detected_time = detected_time

  cv2.drawContours(mask_dilated_eroded, filter_contours, -1, (0, 255, 0), 2)
  frame_out = frame.copy()
  for cnt in filter_contours:
    x, y, w, h = cv2.boundingRect(cnt)
    frame_out = cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 200), 3)


  # cv2.imshow('Frame', frame)
  cv2.imshow('Contour', mask_dilated_eroded)
  cv2.imshow('Frame_final', frame_out)

  if cv2.waitKey(1) & 0xFF == ord('q'):
    cv2.destroyAllWindows()
    break

# cap = cv2.VideoCapture("4KMicromouse Green Gaint 5.19V Running at 2017 California Micromouse Competition(CAMM) 360p.mp4")

# mog2 = cv2.createBackgroundSubtractorMOG2()
# knn = cv2.createBackgroundSubtractorKNN()
# gmg = cv2.bgsegm.createBackgroundSubtractorGMG()

# while True:
#     ret, frame = cap.read()
#     if not ret:
#         break

#     fg_mog2 = mog2.apply(frame)
#     fg_knn = knn.apply(frame)
#     fg_gmg = gmg.apply(frame)

#     cv2.imshow("MOG2", fg_mog2)
#     cv2.imshow("KNN", fg_knn)
#     cv2.imshow("GMG", fg_gmg)

#     if cv2.waitKey(30) & 0xFF == ord('q'):
#         break

# cap.release()
# cv2.destroyAllWindows()