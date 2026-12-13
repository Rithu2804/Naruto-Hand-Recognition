import mediapipe as mp
import cv2
import time
import HandTrackingModule as htm

detector=htm.handDetector()

def main():
    print("MAIN STARTED")
    prev=0
    cur=0
    alp=0.6
    cap=cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 780)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    fire_start = None
    fire_hands = None

    FIRE_DURATION = 10
    fire = cv2.imread("test1.png", cv2.IMREAD_UNCHANGED)
    fire = cv2.resize(fire, (200, 200))

    chidori = cv2.imread("chidori.png", cv2.IMREAD_UNCHANGED)
    chidori = cv2.resize(chidori, (300, 200))

    while True:
        res,frame=cap.read()
        frame = cv2.flip(frame, 1)
        frame=detector.findHands(frame)

        now=time.time()
    
        if detector.result.multi_hand_landmarks:

            hand_count = len(detector.result.multi_hand_landmarks)

            for i, handLms in enumerate(detector.result.multi_hand_landmarks):

                lmList=detector.findPositions(frame,handNo=i,draw=False)
                handType = detector.result.multi_handedness[i].classification[0].label
                fingers=detector.fingerStatus(lmList,handType)
                print(fingers)

            if hand_count==2:
                left = None
                right = None

                for i in range(hand_count):
                    handType = detector.result.multi_handedness[i].classification[0].label
                    lmList = detector.findPositions(frame, handNo=i, draw=False)

                    if handType == "Left":
                        left = lmList

                    elif handType == "Right":
                        right = lmList

                if left is not None and right is not None:
                
                    l1=detector.recognizeHare(left,"Left")
                    r1=detector.recognizeHare(right,"Right")

                    if detector.RecognizeRam(left) and detector.RecognizeRam(right):
                                        
                        if fire_start is None:
                            fire_start = now
                            print("RAM JUTSU ACTIVATED!") 
                    

                    elif l1 and r1:
                        detector.drawChidori(frame,chidori,left,right,now)    
                
                    
                    
                    if fire_start is not None:
                        fire_hands = [left, right] 
                else:
                    fire_hands = None

            else:
                fire_hands = None

        if fire_start is not None and fire_hands is not None:
            detector.drawFire(frame,fire, fire_hands[0], fire_hands[1],now)
        elif fire_start is not None and fire_hands is None:
                fire_start = None
                fire_hands = None
        cur=time.time()
        fps=1/(cur-prev)
        prev=cur
        
        cv2.imshow("My video",frame)
        if cv2.waitKey(20) & 0xFF==ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()

if __name__=="__main__":
    main()