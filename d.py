from scipy.spatial import distance as dist
from imutils.video import VideoStream
from imutils import face_utils
import numpy as np
import imutils
import time
import dlib
import cv2
import playsound
import os
from collections import deque

class AdvancedDrowsinessDetector:
    def __init__(self):
        # Conservative thresholds for better accuracy
        self.EYE_AR_THRESH = 0.25
        self.EYE_AR_CONSEC_FRAMES = 10
        self.YAWN_THRESH = 0.5
        self.YAWN_CONSEC_FRAMES = 8
        self.HEAD_TILT_THRESH = 20
        
        # Calibration
        self.normal_ear = 0.30
        self.calibrated = False
        self.calibration_frames = 30
        self.ear_calibration_data = []
        
        # State tracking
        self.ear_history = deque(maxlen=15)
        self.blink_counter = 0
        self.eyes_closed = False
        self.eye_closed_start = 0
        self.drowsy_frames = 0
        self.yawn_frames = 0
        
    def calculate_ear(self, eye):
        """More accurate EAR calculation"""
        try:
            # Vertical distances
            A = dist.euclidean(eye[1], eye[5])
            B = dist.euclidean(eye[2], eye[4])
            # Horizontal distance
            C = dist.euclidean(eye[0], eye[3])
            
            if C == 0:
                return 0.0
                
            ear = (A + B) / (2.0 * C)
            
            # Validate reasonable range
            if ear < 0.1 or ear > 0.4:
                return 0.0
                
            return ear
            
        except Exception as e:
            return 0.0
    
    def calibrate_system(self, left_eye, right_eye, head_stable=True):
        """Calibrate system with user's normal eye state"""
        if not self.calibrated and head_stable:
            left_ear = self.calculate_ear(left_eye)
            right_ear = self.calculate_ear(right_eye)
            
            if left_ear > 0 and right_ear > 0:
                ear = (left_ear + right_ear) / 2.0
                
                if 0.2 <= ear <= 0.4:  # Valid EAR range
                    self.ear_calibration_data.append(ear)
                    
                    if len(self.ear_calibration_data) >= self.calibration_frames:
                        self.normal_ear = np.median(self.ear_calibration_data)
                        self.EYE_AR_THRESH = self.normal_ear * 0.70  # 30% drop indicates closure
                        self.calibrated = True
                        print(f"✅ Calibration complete! Normal EAR: {self.normal_ear:.3f}, Threshold: {self.EYE_AR_THRESH:.3f}")
                        return True
        return False
    
    def get_smoothed_ear(self, left_eye, right_eye):
        """Get smoothed EAR with validation"""
        left_ear = self.calculate_ear(left_eye)
        right_ear = self.calculate_ear(right_eye)
        
        if left_ear == 0 or right_ear == 0:
            # Return previous value if current is invalid
            return self.ear_history[-1] if self.ear_history else 0.25
        
        # Use minimum for conservative detection
        ear = min(left_ear, right_ear)
        
        # Smooth with history
        self.ear_history.append(ear)
        
        if len(self.ear_history) >= 5:
            # Use median to filter outliers
            smoothed_ear = np.median(list(self.ear_history))
        else:
            smoothed_ear = ear
            
        return smoothed_ear
    
    def detect_eye_closure(self, ear, timestamp):
        """Detect eye closure state"""
        if ear < self.EYE_AR_THRESH:
            if not self.eyes_closed:
                self.eyes_closed = True
                self.eye_closed_start = timestamp
                self.blink_counter += 1
            return True
        else:
            self.eyes_closed = False
            return False
    
    def calculate_head_pose(self, shape):
        """Calculate head pose"""
        try:
            left_eye_center = np.mean(shape[36:42], axis=0)
            right_eye_center = np.mean(shape[42:48], axis=0)
            
            dY = right_eye_center[1] - left_eye_center[1]
            dX = right_eye_center[0] - left_eye_center[0]
            angle = np.degrees(np.arctan2(dY, dX))
            
            return {
                'head_tilt': abs(angle),
                'is_stable': abs(angle) < 15,
                'angle': angle
            }
            
        except Exception as e:
            return {'head_tilt': 0, 'is_stable': False, 'angle': 0}
    
    def detect_yawn(self, shape):
        """Detect yawn using mouth aspect ratio"""
        try:
            # Mouth outer points
            A = dist.euclidean(shape[50], shape[58])  # Top to bottom
            B = dist.euclidean(shape[48], shape[54])  # Left to right
            
            if B == 0:
                return 0, False
                
            mar = A / B
            
            return mar, mar > self.YAWN_THRESH
            
        except Exception as e:
            return 0, False
    
    def is_prolonged_closure(self, timestamp):
        """Check if eyes are closed for too long"""
        if self.eyes_closed:
            closure_duration = timestamp - self.eye_closed_start
            return closure_duration > 2.0  # 2 seconds
        return False
    
    def calculate_blink_rate(self, timestamp, window_seconds=30):
        """Calculate blink rate per minute"""
        if self.blink_counter < 2:
            return 15.0  # Default normal blink rate
            
        # Simple blink rate calculation
        blink_rate = (self.blink_counter / window_seconds) * 60
        return min(30.0, max(5.0, blink_rate))
    
    def analyze_drowsiness(self, left_eye, right_eye, shape, timestamp):
        """Comprehensive drowsiness analysis"""
        # Get EAR
        ear = self.get_smoothed_ear(left_eye, right_eye)
        
        # Detect eye closure
        eye_closed = self.detect_eye_closure(ear, timestamp)
        
        # Get head pose
        head_pose = self.calculate_head_pose(shape)
        
        # Detect yawn
        mar, is_yawning = self.detect_yawn(shape)
        
        # Calculate blink rate
        blink_rate = self.calculate_blink_rate(timestamp)
        
        # Check prolonged closure
        prolonged_closure = self.is_prolonged_closure(timestamp)
        
        # Calculate drowsiness score (0-100)
        score = 0
        
        if eye_closed:
            score += 30
        if prolonged_closure:
            score += 40
        if blink_rate < 8:  # Low blink rate
            score += 20
        elif blink_rate > 25:  # High blink rate
            score += 15
        if head_pose['head_tilt'] > self.HEAD_TILT_THRESH:
            score += 15
        if is_yawning:
            score += 25
            
        drowsiness_score = min(100, score)
        
        # Update counters
        if eye_closed:
            self.drowsy_frames += 1
        else:
            self.drowsy_frames = max(0, self.drowsy_frames - 1)
            
        if is_yawning:
            self.yawn_frames += 1
        else:
            self.yawn_frames = max(0, self.yawn_frames - 1)
        
        metrics = {
            'ear': ear,
            'eye_closed': eye_closed,
            'blink_rate': blink_rate,
            'head_tilt': head_pose['head_tilt'],
            'yawn_mar': mar,
            'is_yawning': is_yawning,
            'prolonged_closure': prolonged_closure,
            'calibrated': self.calibrated,
            'drowsy_frames': self.drowsy_frames,
            'yawn_frames': self.yawn_frames
        }
        
        return drowsiness_score, metrics

class CarAnimation:
    def __init__(self, width=400, height=300):
        self.width = width
        self.height = height
        self.car_position = 1  # 0: left, 1: center, 2: right
        self.lane_width = width // 3
        self.car_changing = False
        self.target_lane = 1
        self.change_progress = 0
        self.change_speed = 0.1
        
    def change_lane(self, target_lane):
        if not self.car_changing and 0 <= target_lane <= 2 and target_lane != self.car_position:
            self.car_changing = True
            self.target_lane = target_lane
            self.change_progress = 0
            return True
        return False
    
    def update_car_position(self):
        if self.car_changing:
            self.change_progress += self.change_speed
            if self.change_progress >= 1:
                self.car_position = self.target_lane
                self.car_changing = False
                self.change_progress = 0
                return True
        return False
    
    def get_car_x_position(self):
        if self.car_changing:
            start_x = self.lane_width * self.car_position + self.lane_width // 2
            end_x = self.lane_width * self.target_lane + self.lane_width // 2
            return int(start_x + (end_x - start_x) * self.change_progress)
        else:
            return self.lane_width * self.car_position + self.lane_width // 2
    
    def draw_road_scene(self):
        scene = np.ones((self.height, self.width, 3), dtype=np.uint8) * 50
        
        # Draw road
        cv2.rectangle(scene, (0, 0), (self.width, self.height), (40, 40, 40), -1)
        
        # Draw lane dividers
        for i in range(1, 3):
            x = i * self.lane_width
            cv2.line(scene, (x, 0), (x, self.height), (255, 255, 255), 2)
        
        # Draw car
        car_x = self.get_car_x_position()
        car_y = self.height - 80
        
        # Car body
        car_color = (0, 0, 220)
        cv2.rectangle(scene, (car_x-30, car_y-15), (car_x+30, car_y+15), car_color, -1)
        
        # Windows
        cv2.rectangle(scene, (car_x-25, car_y-12), (car_x+25, car_y-5), (200, 220, 255), -1)
        
        # Wheels
        wheel_color = (30, 30, 30)
        cv2.circle(scene, (car_x-20, car_y+15), 8, wheel_color, -1)
        cv2.circle(scene, (car_x+20, car_y+15), 8, wheel_color, -1)
        
        # Lane information
        lanes = ["LEFT", "CENTER", "RIGHT"]
        for i, lane in enumerate(lanes):
            x_pos = i * self.lane_width + self.lane_width // 2
            color = (0, 255, 0) if i == self.car_position else (150, 150, 150)
            cv2.putText(scene, lane, (x_pos-25, 25), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        
        return scene

class AlertSystem:
    def __init__(self, car_animation):
        self.detector = AdvancedDrowsinessDetector()
        self.car_animation = car_animation
        self.alert_triggered = False
        self.last_alert_time = 0
        self.alert_cooldown = 5  # seconds
        
    def trigger_alert(self, level, message):
        """Trigger alert with sound and message"""
        current_time = time.time()
        
        # Prevent spam alerts
        if current_time - self.last_alert_time < self.alert_cooldown:
            return
            
        self.last_alert_time = current_time
        self.alert_triggered = True
        
        alert_types = {
            1: "⚠️ WARNING: Signs of drowsiness detected",
            2: "🚨 ALERT: High drowsiness level!",
            3: "🚨🚨 EMERGENCY: Critical drowsiness!"
        }
        
        print(f"{alert_types.get(level, 'Alert')}: {message}")
        
        # Play alert sound for level 2 and 3
        if level >= 2:
            try:
                playsound.playsound("alert.wav")
            except:
                print("🔊 Alert sound should play here")
        
        # Emergency lane change for level 3
        if level == 3:
            self.trigger_emergency_lane_change()
    
    def trigger_emergency_lane_change(self):
        """Trigger emergency lane change to safest lane"""
        current_lane = self.car_animation.car_position
        
        # Choose safest lane (prefer center, then left)
        if current_lane != 1:
            safe_lane = 1
        else:
            safe_lane = 0
            
        if self.car_animation.change_lane(safe_lane):
            print(f"🛣️ EMERGENCY: Changing to lane {safe_lane} for safety!")
    
    def evaluate_condition(self, left_eye, right_eye, shape, timestamp):
        """Evaluate driver condition and trigger alerts if needed"""
        # Calibrate if needed
        head_pose = self.detector.calculate_head_pose(shape)
        if not self.detector.calibrated:
            self.detector.calibrate_system(left_eye, right_eye, head_pose['is_stable'])
            return 0, {}, False, False
        
        # Analyze drowsiness
        drowsiness_score, metrics = self.detector.analyze_drowsiness(left_eye, right_eye, shape, timestamp)
        
        # Determine alert level
        is_drowsy = False
        is_yawning = False
        alert_level = 0
        
        # Yawn detection alert
        if metrics['is_yawning'] and self.detector.yawn_frames >= self.detector.YAWN_CONSEC_FRAMES:
            is_yawning = True
            alert_level = 1
            self.trigger_alert(1, f"Frequent yawning detected (MAR: {metrics['yawn_mar']:.2f})")
        
        # Drowsiness alerts
        if drowsiness_score >= 60 and self.detector.drowsy_frames >= self.detector.EYE_AR_CONSEC_FRAMES:
            is_drowsy = True
            if drowsiness_score >= 80:
                alert_level = 3
                self.trigger_alert(3, f"Critical drowsiness! Score: {drowsiness_score:.1f}%")
            elif drowsiness_score >= 70:
                alert_level = 2
                self.trigger_alert(2, f"High drowsiness! Score: {drowsiness_score:.1f}%")
            else:
                alert_level = 1
                self.trigger_alert(1, f"Drowsiness detected! Score: {drowsiness_score:.1f}%")
        
        # Reset alert if conditions improve
        if drowsiness_score < 40 and not metrics['is_yawning']:
            self.alert_triggered = False
        
        return drowsiness_score, metrics, is_drowsy, is_yawning
    
    def reset_system(self):
        """Reset the alert system"""
        self.detector = AdvancedDrowsinessDetector()
        self.alert_triggered = False
        print("🔄 System reset - recalibration needed")

def main():
    print("🚗 Starting Drowsiness Detection System...")
    
    # Check for required files
    if not os.path.exists("haarcascade_frontalface_default.xml"):
        print("❌ ERROR: haarcascade_frontalface_default.xml not found!")
        print("Please download it from OpenCV GitHub repository")
        return
    
    if not os.path.exists("shape_predictor_68_face_landmarks.dat"):
        print("❌ ERROR: shape_predictor_68_face_landmarks.dat not found!")
        print("Please download it from dlib's website")
        return
    
    # Load models
    try:
        face_detector = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
        landmark_predictor = dlib.shape_predictor('shape_predictor_68_face_landmarks.dat')
        print("✅ AI models loaded successfully!")
    except Exception as e:
        print(f"❌ Error loading models: {e}")
        return
    
    # Start camera
    try:
        vs = VideoStream(src=0).start()
        time.sleep(2.0)
        print("✅ Camera started successfully!")
    except Exception as e:
        print(f"❌ Camera error: {e}")
        return
    
    # Initialize systems
    car_animation = CarAnimation()
    alert_system = AlertSystem(car_animation)
    
    print("\n" + "="*50)
    print("🔧 CALIBRATION INSTRUCTIONS:")
    print("1. Look straight at the camera")
    print("2. Keep your eyes open normally")
    print("3. Hold still for 2-3 seconds")
    print("4. Wait for calibration complete message")
    print("="*50)
    print("\nControls:")
    print("  'q' - Quit")
    print("  'r' - Reset system") 
    print("  'l' - Test lane change")
    print("  'a' - Test alert sound")
    print("\n")
    
    # Fixed dimensions
    FACE_FRAME_WIDTH = 400
    FACE_FRAME_HEIGHT = 300

    while True:
        try:
            frame = vs.read()
            if frame is None:
                break
                
            current_time = time.time()
            
            # Resize frame
            face_frame = cv2.resize(frame, (FACE_FRAME_WIDTH, FACE_FRAME_HEIGHT))
            gray = cv2.cvtColor(face_frame, cv2.COLOR_BGR2GRAY)
            
            # Enhance contrast for better detection
            gray = cv2.equalizeHist(gray)
            
            # Update animation
            car_animation.update_car_position()
            road_scene = car_animation.draw_road_scene()
            
            # Detect faces
            rects = face_detector.detectMultiScale(
                gray, 
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30, 30)
            )
            
            face_detected = False
            drowsiness_score = 0
            metrics = {}
            
            for (x, y, w, h) in rects:
                face_detected = True
                
                # Get facial landmarks
                rect = dlib.rectangle(int(x), int(y), int(x + w), int(y + h))
                shape = landmark_predictor(gray, rect)
                shape = face_utils.shape_to_np(shape)
                
                # Extract facial features
                left_eye = shape[36:42]
                right_eye = shape[42:48]
                mouth = shape[48:68]
                
                # Evaluate condition
                drowsiness_score, metrics, is_drowsy, is_yawning = alert_system.evaluate_condition(
                    left_eye, right_eye, shape, current_time
                )
                
                # Draw facial features with color coding
                eye_color = (0, 255, 0)  # Green
                if metrics.get('eye_closed', False):
                    eye_color = (0, 0, 255)  # Red when closed
                elif is_drowsy:
                    eye_color = (0, 165, 255)  # Orange when drowsy
                
                mouth_color = (0, 255, 255)  # Yellow
                if is_yawning:
                    mouth_color = (0, 0, 255)  # Red when yawning
                
                cv2.drawContours(face_frame, [cv2.convexHull(left_eye)], -1, eye_color, 1)
                cv2.drawContours(face_frame, [cv2.convexHull(right_eye)], -1, eye_color, 1)
                cv2.drawContours(face_frame, [mouth], -1, mouth_color, 1)
                cv2.rectangle(face_frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
                
                # Display status
                status_text = "NORMAL ✅"
                status_color = (0, 255, 0)
                
                if is_drowsy:
                    status_text = "DROWSY! 🚨"
                    status_color = (0, 0, 255)
                elif is_yawning:
                    status_text = "YAWNING! ⚠️"
                    status_color = (0, 165, 255)
                
                cv2.putText(face_frame, status_text, (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
                
                # Display metrics
                y_offset = 60
                info_lines = [
                    f"EAR: {metrics.get('ear', 0):.3f}",
                    f"Score: {drowsiness_score:.1f}%",
                    f"Blinks: {metrics.get('blink_rate', 0):.1f}/min",
                    f"Head Tilt: {metrics.get('head_tilt', 0):.1f}°",
                    f"Yawn MAR: {metrics.get('yawn_mar', 0):.2f}",
                    f"Eye Closed: {'YES' if metrics.get('eye_closed', False) else 'NO'}"
                ]
                
                for line in info_lines:
                    cv2.putText(face_frame, line, (10, y_offset), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                    y_offset += 20
                
                # Calibration status
                if not alert_system.detector.calibrated:
                    progress = len(alert_system.detector.ear_calibration_data)
                    total = alert_system.detector.calibration_frames
                    cv2.putText(face_frame, f"CALIBRATING: {progress}/{total}", (10, y_offset), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
                else:
                    cv2.putText(face_frame, "CALIBRATED ✅", (10, y_offset), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
            
            if not face_detected:
                cv2.putText(face_frame, "NO FACE DETECTED", (100, 150), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            # Combine frames
            combined = np.hstack([face_frame, road_scene])
            
            # Add separator and labels
            cv2.line(combined, (FACE_FRAME_WIDTH, 0), (FACE_FRAME_WIDTH, FACE_FRAME_HEIGHT), (255, 255, 255), 2)
            cv2.putText(combined, "FACE ANALYSIS", (120, 280),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            cv2.putText(combined, "ROAD VIEW", (FACE_FRAME_WIDTH + 120, 280),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            
            cv2.imshow("Drowsiness Detection System", combined)
            
            # Handle keys
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                alert_system.reset_system()
            elif key == ord('l'):
                safe_lane = 0 if car_animation.car_position != 0 else 2
                if car_animation.change_lane(safe_lane):
                    print(f"🛣️ Manual lane change to lane {safe_lane}")
            elif key == ord('a'):
                alert_system.trigger_alert(2, "Test alert - this is a drill!")
                
        except Exception as e:
            print(f"⚠️ Error in main loop: {e}")
            continue
    
    # Cleanup
    cv2.destroyAllWindows()
    vs.stop()
    print("🛑 System shutdown complete")

if __name__ == "__main__":
    main()