import cv2
import mediapipe as mp
import csv

# Setup
cap = cv2.VideoCapture(1)
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=2)
mp_draw = mp.solutions.drawing_utils

# CSV Setup
csv_filename = 'sign_language_data.csv'

# Open CSV once for the session
csv_file = open(csv_filename, mode='a', newline='')
csv_writer = csv.writer(csv_file)

print("Press letter key (a-z) to label and save current pose.")
print("Press 'q' to quit.")

while True:
    success, img = cap.read()
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    detected_gesture = "No Hand Detected"
    current_landmarks = []

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Collect landmark coordinates
            current_landmarks = []
            for lm in hand_landmarks.landmark:
                current_landmarks.extend([lm.x, lm.y, lm.z])

            detected_gesture = "Hand Detected - Press key to save"

    # Display instructions
    cv2.putText(img, detected_gesture, (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Sign Language Data Collection", img)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break

    # check for all the keys from a-z using the number version in code. 
    if 97 <= key <= 122:  # ASCII 
        if current_landmarks:
            label = chr(key).upper()  # Save as uppercase
            current_landmarks.append(label)
            csv_writer.writerow(current_landmarks)
            print(f"Saved hand pose as label: {label}")

cap.release()
cv2.destroyAllWindows()
csv_file.close()
