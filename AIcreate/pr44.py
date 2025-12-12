import cv2
import mediapipe as mp


mp_pose = mp.solutions.pose
pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
image = cv2.imread('images/image.jpg') 
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) 
results = pose.process(image) 
mp_drawing = mp.solutions.drawing_utils
annotated_image = image.copy()
if results.pose_landmarks:
    mp_drawing.draw_landmarks(annotated_image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

cv2.imshow('Mediapipe Pose', annotated_image) 
cv2.waitKey(0) 
cv2.destroyAllWindows()