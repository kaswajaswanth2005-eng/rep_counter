import cv2
import mediapipe as mp
import numpy as np
import time
from collections import deque

# Initialize MediaPipe Pose
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

# Setup Pose function
# Lowered confidence to accommodate user's lighting/camera (< 0.5 visibility)
pose = mp_pose.Pose(
    min_detection_confidence=0.3,
    min_tracking_confidence=0.3,
    model_complexity=1
)

def calculate_angle_3d(a, b, c):
    """
    Calculates the 3D angle between three landmarks a, b, c using vector dot product.
    Args:
        a, b, c: MediaPipe landmark objects (with x, y, z attributes)
    Returns: 
        Angle in degrees (0 to 180)
    """
    p1 = np.array([a.x, a.y, a.z])
    p2 = np.array([b.x, b.y, b.z]) # Joint (Vertex)
    p3 = np.array([c.x, c.y, c.z])

    # Vectors
    v1 = p1 - p2
    v2 = p3 - p2

    # Calculate cosine of angle
    cosine_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
    
    # Clip for safety domain errors with arccos
    cosine_angle = np.clip(cosine_angle, -1.0, 1.0)
    
    angle = np.degrees(np.arccos(cosine_angle))
    
    return angle

def main():
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open video capture.")
        return

    # Counter variables
    counter = 0
    stage = None 
    
    # Flash Effect Variable
    flash_counter = 0
    
    # Smoothing parameters
    angle_history = deque(maxlen=10)
    
    # --- THRESHOLDS (Relaxed for User) ---
    DOWN_THRESHOLD = 130 # Extension (was 150) - Much easier to "reset"
    UP_THRESHOLD = 75    # Flexion (was 50) - Much easier to "curl"
    
    # --- CALIBRATION STATES ---
    calib_state = "WAITING"
    hold_start_time = 0
    HOLD_DURATION = 3 
    
    # --- SIDE LOCKING ---
    locked_side = None 
    
    # Auto-Reset Logic
    loss_frames = 0
    MAX_LOSS_FRAMES = 45 # Increased buffer (1.5s)
    RESET_VIS_THRESHOLD = 0.15 # Lowered: only reset if REALLY lost

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Recolor image to RGB
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False

        # Make detection
        results = pose.process(image)

        # Recolor back to BGR
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        
        h, w, c = image.shape

        try:
            if not results.pose_landmarks:
                raise ValueError("No landmarks")

            # We need standard landmarks for drawing/coordinates on screen
            landmarks_2d = results.pose_landmarks.landmark
            
            # We need WORLD landmarks for accurate angle calculation
            landmarks_3d = results.pose_world_landmarks.landmark

            # 1. DETERMINE SIDE (Use 2D visibility)
            if locked_side is None:
                left_vis = landmarks_2d[mp_pose.PoseLandmark.LEFT_SHOULDER.value].visibility
                right_vis = landmarks_2d[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].visibility
                
                use_left = True
                if right_vis > left_vis:
                    use_left = False
            else:
                use_left = (locked_side == "Left")

            # 2. SELECT INDICES
            if use_left:
                current_side_name = "Left"
                shoulder_idx = mp_pose.PoseLandmark.LEFT_SHOULDER.value
                elbow_idx = mp_pose.PoseLandmark.LEFT_ELBOW.value
                wrist_idx = mp_pose.PoseLandmark.LEFT_WRIST.value
            else:
                current_side_name = "Right"
                shoulder_idx = mp_pose.PoseLandmark.RIGHT_SHOULDER.value
                elbow_idx = mp_pose.PoseLandmark.RIGHT_ELBOW.value
                wrist_idx = mp_pose.PoseLandmark.RIGHT_WRIST.value

            # Check Visibility of ACTIVE/LOCKED side
            vis_shoulder = landmarks_2d[shoulder_idx].visibility
            vis_elbow = landmarks_2d[elbow_idx].visibility
            vis_wrist = landmarks_2d[wrist_idx].visibility
            
            min_vis = min(vis_shoulder, vis_elbow, vis_wrist)
            
            # --- DEBUG VISIBILITY ---
            # Show visibility scores to help user debug lighting/position
            debug_y = h - 100
            cv2.putText(image, f"L-Vis: {landmarks_2d[mp_pose.PoseLandmark.LEFT_SHOULDER.value].visibility:.2f}", 
                        (10, debug_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
            cv2.putText(image, f"R-Vis: {landmarks_2d[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].visibility:.2f}", 
                        (10, debug_y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
            cv2.putText(image, f"Active Vis: {min_vis:.2f}", 
                        (10, debug_y + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255) if min_vis > 0.5 else (0, 0, 255), 1, cv2.LINE_AA)

            # AUTO-RESET if locked signal is lost
            if locked_side is not None:
                if min_vis < RESET_VIS_THRESHOLD:
                    loss_frames += 1
                    cv2.putText(image, "LOW SIGNAL...", (w - 250, h - 50), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
                    if loss_frames > MAX_LOSS_FRAMES:
                        print("Evaluation reset due to signal loss")
                        locked_side = None
                        calib_state = "WAITING"
                        stage = None
                        loss_frames = 0
                else:
                    loss_frames = 0

            # 3. GET 3D LANDMARKS FOR CALCULATION
            shoulder_3d = landmarks_3d[shoulder_idx]
            elbow_3d = landmarks_3d[elbow_idx]
            wrist_3d = landmarks_3d[wrist_idx]
            
            # Calculate 3D Angle
            angle = calculate_angle_3d(shoulder_3d, elbow_3d, wrist_3d)
            
            # Average angle
            angle_history.append(angle)
            smooth_angle = np.mean(angle_history)

            # 4. GET 2D COORDINATES FOR DRAWING (Visualization)
            elbow_pt_2d = [landmarks_2d[elbow_idx].x, landmarks_2d[elbow_idx].y]
            
            # Visualize angle
            cv2.putText(image, str(int(smooth_angle)), 
                        tuple(np.multiply(elbow_pt_2d, [w, h]).astype(int)), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)

            # ---------------------------------------------------------
            # STATE MACHINE LOGIC
            # ---------------------------------------------------------

            if calib_state == "WAITING":
                cv2.putText(image, "STAND STRAIGHT", (100, int(h/2) - 30), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 165, 255), 3, cv2.LINE_AA)
                cv2.putText(image, "EXTEND ARM TO START", (50, int(h/2) + 30), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
                
                # Relaxed calibration start (was 155)
                if smooth_angle > 135:
                    calib_state = "HOLDING"
                    hold_start_time = time.time()
                    locked_side = current_side_name 
            
            elif calib_state == "HOLDING":
                elapsed = time.time() - hold_start_time
                remaining = HOLD_DURATION - elapsed
                
                if smooth_angle < 130: 
                    calib_state = "WAITING"
                    locked_side = None 
                
                if remaining <= 0:
                    calib_state = "ACTIVE"
                    flash_counter = 10 
                else:
                    cv2.putText(image, f"HOLD... {int(remaining)+1}", (200, int(h/2)), 
                                cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 255), 4, cv2.LINE_AA)
                    cv2.putText(image, f"Locking: {locked_side}", (200, int(h/2)+60), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)

            elif calib_state == "ACTIVE":
                # -----------------
                # COUNTING LOGIC (With 3D Accuracy)
                # -----------------
                if smooth_angle > DOWN_THRESHOLD:
                    stage = "down"
                
                if smooth_angle < UP_THRESHOLD and stage == 'down':
                    stage = "up"
                    counter += 1
                    flash_counter = 5 
                    print(f"Curl completed! Count: {counter}")
                
                # Feedback Strings
                if stage == 'down' and smooth_angle > 60 and smooth_angle < 140:
                     cv2.putText(image, "CURL UP!", (w - 300, 150), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2, cv2.LINE_AA)
                elif stage == 'up' and smooth_angle < 140 and smooth_angle > 60:
                     cv2.putText(image, "EXTEND FULLY!", (w - 350, 150), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2, cv2.LINE_AA)
                
                # Progress Bar
                percentage = np.interp(smooth_angle, (UP_THRESHOLD, DOWN_THRESHOLD), (100, 0))
                bar_height = np.interp(smooth_angle, (UP_THRESHOLD, DOWN_THRESHOLD), (100, 380))
                
                cv2.rectangle(image, (600, 100), (630, 380), (255, 255, 255), 1)
                bar_color = (0, 255, 0)
                if percentage < 50: bar_color = (0, 165, 255)
                if percentage == 0: bar_color = (0, 0, 255)
                
                cv2.rectangle(image, (600, int(bar_height)), (630, 380), bar_color, -1)
                cv2.putText(image, f'{int(percentage)}%', (580, 90), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

                cv2.putText(image, "ACTIVE MODE", (w - 200, 30), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
                cv2.putText(image, f"LOCKED: {locked_side}", (w - 200, 60), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

            # Warning
            if 'min_vis' in locals() and min_vis < 0.3:
                cv2.putText(image, "LOW VISIBILITY", (200, 50), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)

        except Exception as e:
            side_name = "NO DETECT"
            # print(f"Error: {e}") # Print error for debugging
            pass

        # UI Overlay
        cv2.rectangle(image, (0, 0), (250, 85), (245, 117, 16), -1)
        cv2.putText(image, 'REPS', (15, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(image, str(counter), (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(image, 'STAGE', (85, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        
        stage_text = stage if stage else "--"
        if calib_state != "ACTIVE": stage_text = "WAIT"
        
        stage_color = (255,255,255)
        if stage == 'up': stage_color = (0,255,0) 
        if stage == 'down': stage_color = (0,0,255)
        
        cv2.putText(image, stage_text, (80, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, stage_color, 2, cv2.LINE_AA)
        
        display_side = locked_side if locked_side else "Auto"
        cv2.putText(image, f'{display_side}', (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)

        if results.pose_landmarks:
            mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                                    mp_drawing.DrawingSpec(color=(245,117,66), thickness=2, circle_radius=2),
                                    mp_drawing.DrawingSpec(color=(245,66,230), thickness=2, circle_radius=2)
                                    )

        if flash_counter > 0:
            overlay = image.copy()
            cv2.rectangle(overlay, (0, 0), (w, h), (255, 255, 255), -1)
            alpha = 0.6 if flash_counter > 5 else 0.3 
            image = cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0)
            
            msg = "REP COUNTED!" if calib_state == "ACTIVE" else "START!"
            cv2.putText(image, msg, (int(w/2) - 150, int(h/2)), 
                        cv2. FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3, cv2.LINE_AA)
            flash_counter -= 1

        cv2.imshow('Bicep Curl Counter', image)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
