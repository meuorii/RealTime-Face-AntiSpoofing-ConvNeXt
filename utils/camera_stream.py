import cv2, time
from threading import Thread, Lock

class CameraStream:
    def __init__(self, src=0):
        self.cap = cv2.VideoCapture(src)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT,720)
        self.cap.set(cv2.CAP_PROP_FPS,60)
        self.lock = Lock()
        self.frame=None; self.running=True
        Thread(target=self.update,daemon=True).start()

    def update(self):
        while self.running:
            ret, frame = self.cap.read()
            if not ret: break
            with self.lock: self.frame=frame
            time.sleep(0.001)

    def read(self):
        with self.lock:
            return self.frame.copy() if self.frame is not None else None

    def stop(self):
        self.running=False
        self.cap.release()
