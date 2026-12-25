import cv2

cap = cv2.VideoCapture(0)          # 0 = your default webcam

while True:
    ok, frame = cap.read()         # grab one frame (one photo)
    if not ok:
        break
    cv2.imshow("Camera", frame)    # show it in a window
    if cv2.waitKey(1) & 0xFF == ord('q'):   # press q to quit
        break

cap.release()                      # free the camera
cv2.destroyAllWindows()