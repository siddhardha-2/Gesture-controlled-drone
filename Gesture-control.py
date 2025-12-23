import cv2
import mediapipe as mp
import time
from cflib.crazyflie import Crazyflie
from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
from cflib.crtp import init_drivers

# Use your working URI from scan.py
URI = 'radio://0/81/2M'

# Initialize MediaPipe for hand detection
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.75)
mp_draw = mp.solutions.drawing_utils

# Detect open palm gesture
def is_open_palm(landmarks):
    tips = [8, 12, 16, 20]  # Fingertips
    base = landmarks.landmark[0]
    return all(landmarks.landmark[tip].y < base.y for tip in tips)

# Detect fist gesture
def is_fist(landmarks):
    tips = [8, 12, 16, 20]
    base = landmarks.landmark[0]
    return all(abs(landmarks.landmark[tip].y - base.y) < 0.07 for tip in tips)

# Drone movement functions
def takeoff(cf):
    print("Gesture detected: Open Palm - Taking off")
    cf.commander.send_hover_setpoint(0, 0, 0, 0.3)
    time.sleep(2)
    cf.commander.send_hover_setpoint(0, 0, 0, 0.5)
    time.sleep(2)

def land(cf):
    print("Gesture detected: Fist - Landing")
    cf.commander.send_hover_setpoint(0, 0, 0, 0.2)
    time.sleep(1)
    cf.commander.send_hover_setpoint(0, 0, 0, 0)
    time.sleep(1)
    cf.commander.send_stop_setpoint()

# Main function
def gesture_control():
    init_drivers(enable_debug_driver=False)
    cf = Crazyflie()
    
    try:
        with SyncCrazyflie(URI, cf) as scf:
            cap = cv2.VideoCapture(0)
            print("Webcam started. Show hand gestures to control the drone.")
            print("Press 'q' for emergency land, ESC to exit.")

            gesture_state = "none"
            start_time = time.time()

            while True:
                ret, frame = cap.read()
                if not ret:
                    print("Failed to read from camera.")
                    break

                img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = hands.process(img_rgb)

                if results.multi_hand_landmarks:
                    for handLms in results.multi_hand_landmarks:
                        mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)

                        if is_open_palm(handLms) and gesture_state != "takeoff":
                            takeoff(cf)
                            gesture_state = "takeoff"
                            start_time = time.time()  # reset timer

                        elif is_fist(handLms) and gesture_state != "land":
                            land(cf)
                            gesture_state = "land"

                # Auto stop after 10 sec of hover
                if gesture_state == "takeoff" and time.time() - start_time > 10:
                    print("Auto-landing after 10 seconds.")
                    land(cf)
                    gesture_state = "land"

                # Display camera window
                cv2.imshow("Crazyflie Gesture Control", frame)
                key = cv2.waitKey(1)

                if key == ord('q'):
                    print("Emergency land triggered.")
                    land(cf)
                    break
                elif key == 27:  # ESC key
                    print("Exiting without command.")
                    break

            cap.release()
            cv2.destroyAllWindows()
            cf.commander.send_stop_setpoint()

    except Exception as e:
        print("Connection failed:", e)

# Start the program
if __name__ == "__main__":
    print("Starting Crazyflie Gesture Control...")
    gesture_control()
