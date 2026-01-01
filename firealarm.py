# main.py
import cv2
import numpy as np
import pygame
import time

ALARM_FILE = "fire alarm.wav"   # must be in the same folder (or use .wav)

# initialize pygame mixer once
pygame.mixer.init()
try:
    alarm_sound = pygame.mixer.Sound(ALARM_FILE)
except Exception as e:
    print("ERROR loading sound:", e)
    alarm_sound = None

def play_alarm():
    if alarm_sound:
        # stop any already-playing sound and play fresh
        try:
            alarm_sound.stop()
            alarm_sound.play()
        except Exception as e:
            print("Play error:", e)

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Could not open webcam.")
        return

    # HSV ranges for "fire-like" colors — tweak if necessary
    lower_fire = np.array([0, 100, 100])    # red/orange lower bound
    upper_fire = np.array([35, 255, 255])   # orange/yellow upper bound

    PIXEL_THRESHOLD = 4000   # sensitivity: adjust lower->more sensitive
    PLAY_COOLDOWN = 2.0       # seconds between plays
    last_play_time = 0

    print("Starting webcam. Press 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_small = cv2.resize(frame, (640, 480))
        hsv = cv2.cvtColor(frame_small, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, lower_fire, upper_fire)

        # reduce noise
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel, iterations=1)

        fire_pixels = cv2.countNonZero(mask)

        if fire_pixels > PIXEL_THRESHOLD:
            cv2.putText(frame_small, "FIRE!", (10,35),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,255), 2, cv2.LINE_AA)
            # only play if cooldown passed
            if time.time() - last_play_time > PLAY_COOLDOWN:
                print("🔥 Fire detected! pixels:", fire_pixels)
                play_alarm()
                last_play_time = time.time()
        else:
            cv2.putText(frame_small, f"Pixels: {fire_pixels}", (10,30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200,200,200), 2, cv2.LINE_AA)

        cv2.imshow("Webcam", frame_small)
        cv2.imshow("Fire mask", mask)            #optional, u can keep or remove this line

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":             # optional, u can keep or remove this line
    main()