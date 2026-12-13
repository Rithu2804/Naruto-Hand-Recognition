import mediapipe as mp
import cv2
import time
import math
import numpy as np
import random
class handDetector():
    def __init__(self,mode=False,maxHands=2,detectionCon=0.7,trackCon=0.7):
        self.mode=mode
        self.maxHands=maxHands
        self.detectionCon=detectionCon
        self.trackCon=trackCon
        
        self.mp_draw=mp.solutions.drawing_utils

        self.mp_hands=mp.solutions.hands
        self.hand = self.mp_hands.Hands(
            static_image_mode=self.mode,
            max_num_hands=self.maxHands,
            model_complexity=1,
            min_detection_confidence=self.detectionCon,
            min_tracking_confidence=self.trackCon
        )
    def findHands(self,frame,draw=True):
        RGB_frame=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
        self.result=self.hand.process(RGB_frame)
        if self.result.multi_hand_landmarks:
                for hand_landmarks in self.result.multi_hand_landmarks:
                    if draw:
                        self.mp_draw.draw_landmarks(frame,hand_landmarks,self.mp_hands.HAND_CONNECTIONS)
        return frame

    def findPositions(self,frame,handNo=0,draw=True):
        lmList=[]
        if self.result.multi_hand_landmarks:
            myHand=self.result.multi_hand_landmarks[handNo]
            for id,lm in enumerate(myHand.landmark):
                h,w,c=frame.shape
                cx,cy=int(lm.x*w),int(lm.y*h)
                lmList.append([id,cx,cy])
                if draw:
                    cv2.circle(frame,(cx,cy),7,(255,0,0),cv2.FILLED)
        return lmList

    def countFingers(self,lst,handType):
        cnt=0

        threshold=(lst.landmark[0].y*100-lst.landmark[9].y*100)/2

        if (lst.landmark[5].y*100-lst.landmark[8].y*100)>threshold:
            cnt+=1
        if (lst.landmark[9].y*100-lst.landmark[12].y*100)>threshold:
            cnt+=1
        if (lst.landmark[13].y*100-lst.landmark[16].y*100)>threshold:
            cnt+=1
        if (lst.landmark[17].y*100-lst.landmark[20].y*100)>threshold:
            cnt+=1
        if handType == "Right":
            if lst.landmark[4].x < lst.landmark[5].x:
                cnt += 1
        else:
            if lst.landmark[4].x > lst.landmark[5].x:
                cnt += 1

        return cnt
    
    def fingerStatus(self,lmlist,handType):
        fingers=[]
        if handType == "Right":
            if lmlist[4][1] < lmlist[5][1]:
                fingers.append(1)
            else:
                fingers.append(0)
        else:
            if lmlist[4][1] > lmlist[5][1]:
                fingers.append(1)
            else:
                fingers.append(0)
        if lmlist[8][2]<lmlist[6][2]:
            fingers.append(1)
        else:
            fingers.append(0)
        if lmlist[12][2]<lmlist[10][2]:
            fingers.append(1)
        else:
            fingers.append(0)
        if lmlist[16][2]<lmlist[14][2]:
            fingers.append(1)
        else:
            fingers.append(0)
        if lmlist[20][2]<lmlist[18][2]:
            fingers.append(1)
        else:
            fingers.append(0)
        return fingers 

    def calcAngle(self,lmlist,p1,p2,p3):
        x1,y1=lmlist[p1][1],lmlist[p1][2]
        x2,y2=lmlist[p2][1],lmlist[p2][2]
        x3,y3=lmlist[p3][1],lmlist[p3][2]
        angle=math.degrees(math.atan2(y3-y2,x3-x2)-math.atan2(y1-y2,x1-x2))
        angle=abs(angle)
        if angle>180:
            angle=360-angle
        return angle    

    def RecognizeRam(self,lmList):
        index=self.calcAngle(lmList,5,6,8)
        middle=self.calcAngle(lmList,9,10,12)
        ring=self.calcAngle(lmList,13,14,16)
        pinky=self.calcAngle(lmList,17,18,20)
        #print(index,middle,ring,pinky)
        if index>160 and  middle>160 and ring<150 and pinky<150:
            return True
        return False
    def drawFire(self,frame,fire,leftHand,rightHand,now):
        leftPoints=[0,5,9,13,17]
        lx=sum(leftHand[i][1] for i in leftPoints)//len(leftPoints)
        ly=sum(leftHand[i][2] for i in leftPoints)//len(leftPoints)

        rx = sum(rightHand[i][1] for i in leftPoints) // len(leftPoints)
        ry = sum(rightHand[i][2] for i in leftPoints) // len(leftPoints)
        cx = (lx + rx) // 2
        cy = (ly + ry) // 2

        scale = 1 + 0.08 * math.sin(now * 8)
        h, w = fire.shape[:2]
        new_w = int(w * scale)
        new_h = int(h * scale)

        animated_fire = cv2.resize(fire, (new_w, new_h))
        # Create glow
        glow = cv2.GaussianBlur(animated_fire[:, :, :3],(51, 51),0)
        # Increase glow brightness
        glow = cv2.convertScaleAbs(glow, alpha=1.5, beta=30)
        glow_bgra = cv2.cvtColor(glow, cv2.COLOR_BGR2BGRA)
        glow_bgra[:, :, 3] = animated_fire[:, :, 3]

        cy = cy + int(5 * math.sin(now * 6))
        x = max(0, min(cx - new_w // 2, frame.shape[1] - new_w))
        y = max(0, min(cy - new_h // 2, frame.shape[0] - new_h))

        roi = frame[y:y+new_h, x:x+new_w]


        alpha = glow_bgra[:, :, 3] / 255.0
        alpha = alpha[:, :, np.newaxis]

        blended = alpha * glow_bgra[:, :, :3] + (1 - alpha) * roi

        frame[y:y+new_h, x:x+new_w] = blended.astype(np.uint8)

    def recognizeHare(self,lmList,handType):
        index=self.calcAngle(lmList,5,6,8)
        middle=self.calcAngle(lmList,9,10,12)
        ring=self.calcAngle(lmList,13,14,16)
        pinky=self.calcAngle(lmList,17,18,20)
        #thumb=self.calcAngle(lmList,2,3,4)
        
        if index>155 and middle<145 and ring<145 and pinky<145:
            return True
        return False

    
    def drawChidori(self, frame, chidori, leftHand, rightHand, now):

        # Calculate midpoint between both hands
        leftPoints = [0, 5, 9, 13, 17]

        lx = sum(leftHand[i][1] for i in leftPoints) // len(leftPoints)
        ly = sum(leftHand[i][2] for i in leftPoints) // len(leftPoints)

        rx = sum(rightHand[i][1] for i in leftPoints) // len(leftPoints)
        ry = sum(rightHand[i][2] for i in leftPoints) // len(leftPoints)

        cx = (lx + rx) // 2
        cy = (ly + ry) // 2

        # Pulsating animation
        scale = 1 + 0.08 * math.sin(now * 10)

        h, w = chidori.shape[:2]

        new_w = int(w * scale)
        new_h = int(h * scale)

        animated_chidori = cv2.resize(chidori, (new_w, new_h))

        # Create blue glow
        glow = cv2.GaussianBlur(
            animated_chidori[:, :, :3],
            (51, 51),
            0
        )

        glow = cv2.convertScaleAbs(glow, alpha=1.4, beta=15)

        glow_bgra = cv2.cvtColor(glow, cv2.COLOR_BGR2BGRA)

        # Preserve original transparency
        glow_bgra[:, :, 3] = animated_chidori[:, :, 3]

        # Slight vertical movement
        cy = cy + int(5 * math.sin(now * 8))

        # Keep image inside frame
        x1 = max(0, cx - new_w // 2)
        y1 = max(0, cy - new_h // 2)

        x2 = min(frame.shape[1], cx + new_w // 2)
        y2 = min(frame.shape[0], cy + new_h // 2)

        # Crop overlay if it reaches frame boundaries
        overlay = glow_bgra[
            y1 - (cy - new_h // 2):y2 - (cy - new_h // 2),
            x1 - (cx - new_w // 2):x2 - (cx - new_w // 2)
        ]

        roi = frame[y1:y2, x1:x2]

        # Alpha blending
        alpha = overlay[:, :, 3] / 255.0
        alpha = alpha[:, :, np.newaxis]

        blended = alpha * overlay[:, :, :3] + (1 - alpha) * roi

        frame[y1:y2, x1:x2] = blended.astype(np.uint8)




