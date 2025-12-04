
import pickle
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import numpy as np
import os
from torch.utils.data import Dataset, DataLoader
from torch import nn

#%%
os.chdir("C:\\Users\\sakai\\OneDrive\\Documents\\Year4\\Coding_projects\\ASL_recognition")
data_labels = np.load("ASL_processed_data.npz")
data = data_labels['arr_0']
labels = data_labels['arr_1']

x_train, x_test, y_train, y_test = train_test_split(data, labels, test_size=0.2, shuffle=True, stratify=labels)

#%%

model = RandomForestClassifier()
model.fit(data, labels)

yhat = model.predict(x_test)
score = accuracy_score(yhat, y_test)

#%%

#f = open('ASL_model.p', 'wb')
#pickle.dump({'model':model}, f)
#f.close

#%%

import cv2
import numpy as np
import os
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import time
import mediapipe as mp
import os
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
import pickle

#%%

mp_holistic = mp.solutions.holistic #Holistic model
mp_drawing = mp.solutions.drawing_utils #Drawing utilities
mp_hands = mp.solutions.hands
mp_drawing_styles = mp.solutions.drawing_styles

def mediapipe_detection(image, model):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image.flags.writeable = False
    results = model.process(image) #detection using mediapipe
    image.flags.writeable = True
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return image, results


def draw_landmarks(image, results):
    mp_drawing.draw_landmarks(image, results.face_landmarks, mp_holistic.FACEMESH_TESSELATION, 
                              mp_drawing.DrawingSpec(color=(80,110,10), thickness=1, circle_radius=1),
                              mp_drawing.DrawingSpec(color=(80,256,121), thickness=1, circle_radius=1))
    mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS, 
                              mp_drawing.DrawingSpec(color=(80,22,10), thickness=2, circle_radius=4),
                              mp_drawing.DrawingSpec(color=(80,44,121), thickness=2, circle_radius=2))
    mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS, 
                              mp_drawing.DrawingSpec(color=(121,22,76), thickness=2, circle_radius=4),
                              mp_drawing.DrawingSpec(color=(121,44,250), thickness=2, circle_radius=2))
    mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS, 
                              mp_drawing.DrawingSpec(color=(245,117,66), thickness=2, circle_radius=4),
                              mp_drawing.DrawingSpec(color=(245,66,230), thickness=2, circle_radius=2))
    
def draw_hands(image, results):
    for hand_landmarks in results.multi_hand_landmarks:
        mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS, mp_drawing_styles.get_default_hand_landmarks_style(), 
                                  mp_drawing_styles.get_default_hand_connections_style())


def extract_keypoints(results):
    pose = np.array([[res.x, res.y, res.z, res.visibility] for res in results.pose_landmarks.landmark]).flatten() if results.face_landmarks else np.zeros(33*4)
    face = np.array([[res.x, res.y, res.z] for res in results.face_landmarks.landmark]).flatten() if results.face_landmarks else np.zeros(468*3)
    rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten() if results.right_hand_landmarks else np.zeros(21*3)
    lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten() if results.left_hand_landmarks else np.zeros(21*3)
    return np.concatenate([pose, face, rh, lh])    

def extract_hand_keypoints(results):
    for hand_landmarks in results.multi_hand_landmarks:
        hands = np.asarray([[hand_landmarks.landmark[i].x, hand_landmarks.landmark[i].y, hand_landmarks.landmark[i].z] for i in range(len(hand_landmarks.landmark))]).flatten()
    return hands
    
def extract_hands_min_max(results):
    x_coord = []
    y_coord = []
    for hand_landmarks in results.multi_hand_landmarks:
        for i in range(len(hand_landmarks.landmark)):
            x = hand_landmarks.landmark[i].x
            y = hand_landmarks.landmark[i].y
            x_coord.append(x)
            y_coord.append(y)
    x1 = min(x_coord)
    y1 = min(y_coord)
    x2 = max(x_coord)
    y2 = max(y_coord)
    
    return x1, y1, x2, y2
        

#%% for random forest

#labels dictionary
labels_dict = {0:'A', 1:'B', 2:'C', 3:'D', 4:'del', 5:'E', 6:'F', 7:'G', 8:'H', 9:'I', 10:'J', 11:'K', 12:'L', 13:'M', 14:'N', 15:'nothing', 16:'O', 17:'P', 18:'Q', 19:'R', 20:'S', 21:'space', 22:'T', 23:'U', 24:'V', 25:'W', 26:'X', 27:'Y', 28:'Z'}

cap = cv2.VideoCapture(0)

cap = cv2.VideoCapture(0)
with mp_hands.Hands(static_image_mode=True, max_num_hands=2, min_detection_confidence=0.3) as hands:
    while cap.isOpened():
        
        #Read feed
        ret, frame = cap.read()
        H, W, _ = frame.shape
        
        #make detections
        image, results = mediapipe_detection(frame, hands)     
        
        #Draw Landmarks
        if results.multi_hand_landmarks:
            draw_hands(image, results)
            
        #make data and prediction
            data = extract_hand_keypoints(results)
            yhat = model.predict([np.asarray(data)])
            predicted_character = labels_dict[int(yhat[0])]
            print(predicted_character)
        #Show to screen
            x1, y1, x2, y2 = extract_hands_min_max(results)
            x1 = int(x1*W) 
            y1 = int(y1*H) 
            x2 = int(x2*W) 
            y2 = int(y2*H) 
            
            cv2.rectangle(image, (x1,y1), (x2, y2), (0,0,0), 4)
            cv2.putText(image, predicted_character, (x1,y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0,0,0), 3, cv2.LINE_AA)
        
        cv2.imshow('OpenCV Feed', image)

        #breaking gracefully
        if cv2.waitKey(10) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()
    
