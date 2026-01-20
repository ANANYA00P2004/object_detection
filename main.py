"""
Voice-Controlled Object Detection System
Main application file
"""

import cv2
import time
import threading
from ultralytics import YOLO
import speech_recognition as sr
import pyttsx3
import config
import winsound
from queue import Queue, Empty
import numpy as np

class VoiceControlledDetector:
    def __init__(self):
        # Initialize YOLO model
        print("Loading YOLOv11 model...")
        self.model = YOLO('yolo11n.pt')  # Using YOLOv11 nano for speed
        
        # Initialize speech recognition
        self.recognizer = sr.Recognizer()
        self.microphone = sr.Microphone()
        
        # Text-to-speech engine will be initialized in the audio worker thread
        self.tts_engine = None
        
        # System state
        self.is_detecting = False
        self.running = True
        
        # Threading components
        self.detection_thread = None
        self.voice_thread = None
        self.audio_queue = Queue()
        
        # Camera
        self.camera = cv2.VideoCapture(0)
        if not self.camera.isOpened():
            raise Exception("Could not open camera")
        
        print("System initialized. Waiting for voice commands...")
        self.speak("System ready. Say 'Start object detection' to begin.")
    
    def speak(self, text):
        """Convert text to speech"""
        print(f"[AUDIO] {text}")
        self.audio_queue.put(text)
    
    def audio_worker(self):
        """Background thread for audio output"""
        print("[AUDIO] audio worker starting, initializing TTS engine...")
        # Try SAPI5 explicitly on Windows first, fall back to default
        try:
            try:
                self.tts_engine = pyttsx3.init('sapi5')
                print("[AUDIO] Initialized pyttsx3 with 'sapi5' driver.")
            except Exception:
                self.tts_engine = pyttsx3.init()
                print("[AUDIO] Initialized pyttsx3 with default driver.")

            # Apply configured TTS rate if available
            try:
                self.tts_engine.setProperty('rate', config.TTS_RATE)
            except Exception:
                pass

            # Print available voices for debugging
            try:
                voices = self.tts_engine.getProperty('voices')
                print(f"[AUDIO] {len(voices)} voice(s) available")
                for i, v in enumerate(voices[:5]):
                    print(f"[AUDIO] Voice {i}: name={getattr(v, 'name', '')}, id={getattr(v, 'id', '')[:50]}")
            except Exception as e:
                print(f"[AUDIO ERROR] Could not list voices: {e}")

            # Try a short startup test utterance
            try:
                test_msg = "TTS engine ready"
                print(f"[AUDIO PLAY] {test_msg}")
                self.tts_engine.say(test_msg)
                self.tts_engine.runAndWait()
            except Exception as e:
                print(f"[AUDIO ERROR] Startup playback failed: {e}")
                print("[AUDIO] Attempting audible beep fallback...")
                try:
                    winsound.Beep(1000, 200)
                    print("[AUDIO] Beep played.")
                except Exception as e:
                    print(f"[AUDIO ERROR] Beep fallback failed: {e}")

        except Exception as e:
            print(f"[AUDIO ERROR] Failed to initialize TTS engine: {e}")
            print("[AUDIO] Attempting audible beep fallback...")
            try:
                winsound.Beep(1000, 200)
                print("[AUDIO] Beep played.")
            except Exception as e:
                print(f"[AUDIO ERROR] Beep fallback failed: {e}")
            return

        while self.running:
            try:
                text = self.audio_queue.get(timeout=1)
            except Empty:
                continue

            if not text:
                continue

            try:
                print(f"[AUDIO PLAY] {text}")
                self.tts_engine.say(text)
                self.tts_engine.runAndWait()
            except Exception as e:
                if self.running:
                    print(f"[AUDIO ERROR] Playback failed: {e}")
                    # Try beep as fallback so user can confirm audio path
                    try:
                        winsound.Beep(750, 150)
                        print("[AUDIO] Fallback beep played.")
                    except Exception as beep_err:
                        print(f"[AUDIO ERROR] Fallback beep failed: {beep_err}")
    
    def get_position(self, bbox, frame_width):
        """Determine object position relative to user"""
        x_center = (bbox[0] + bbox[2]) / 2
        
        # Divide frame into three sections
        left_threshold = frame_width * 0.33
        right_threshold = frame_width * 0.67
        
        if x_center < left_threshold:
            return "to your left"
        elif x_center > right_threshold:
            return "to your right"
        else:
            return "in front of you"
    
    def detect_objects(self):
        """Continuous object detection loop"""
        while self.is_detecting:
            ret, frame = self.camera.read()
            if not ret:
                print("Failed to grab frame")
                break
            
            # Run YOLO detection
            results = self.model(frame, verbose=False)
            
            # Process results
            detections = []
            for result in results:
                boxes = result.boxes
                for box in boxes:
                    # Extract information
                    cls = int(box.cls[0])
                    conf = float(box.conf[0])
                    bbox = box.xyxy[0].cpu().numpy()
                    
                    # Filter by confidence
                    if conf > 0.5:
                        label = self.model.names[cls]
                        position = self.get_position(bbox, frame.shape[1])
                        detections.append((label, position, conf))
            
            # Generate voice feedback
            if detections:
                # Group similar detections
                unique_detections = {}
                for label, position, conf in detections:
                    key = (label, position)
                    if key not in unique_detections or conf > unique_detections[key]:
                        unique_detections[key] = conf
                
                # Create feedback message
                feedback_parts = []
                for (label, position), conf in unique_detections.items():
                    feedback_parts.append(f"A {label} is detected {position}")
                
                feedback = ". ".join(feedback_parts) + "."
                self.speak(feedback)
            else:
                self.speak("No objects detected.")
            
            # Display frame (optional - for debugging)
            for result in results:
                annotated_frame = result.plot()
                cv2.imshow('Object Detection', annotated_frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                self.is_detecting = False
            
            # Wait for 2 seconds before next detection
            time.sleep(2)
    
    def listen_for_command(self):
        """Listen for voice commands"""
        with self.microphone as source:
            print("Adjusting for ambient noise...")
            self.recognizer.adjust_for_ambient_noise(source, duration=1)
            print("Listening for commands...")
            
            while self.running:
                try:
                    print("\n[Listening...]")
                    audio = self.recognizer.listen(source, timeout=5, phrase_time_limit=5)
                    
                    # Recognize speech
                    command = self.recognizer.recognize_google(audio).lower()
                    print(f"[COMMAND] {command}")
                    
                    # Process commands
                    if "start object detection" in command or "start detection" in command:
                        if not self.is_detecting:
                            self.is_detecting = True
                            self.speak("Starting object detection.")
                            self.detection_thread = threading.Thread(target=self.detect_objects)
                            self.detection_thread.start()
                        else:
                            self.speak("Detection is already running.")
                    
                    elif "stop detecting" in command or "stop detection" in command:
                        if self.is_detecting:
                            self.is_detecting = False
                            self.speak("Stopping object detection.")
                            if self.detection_thread:
                                self.detection_thread.join()
                        else:
                            self.speak("Detection is not running.")
                    
                    elif "exit" in command or "quit" in command:
                        self.speak("Shutting down system.")
                        self.shutdown()
                        break
                
                except sr.WaitTimeoutError:
                    # No speech detected, continue listening
                    continue
                except sr.UnknownValueError:
                    print("[ERROR] Could not understand audio")
                except sr.RequestError as e:
                    print(f"[ERROR] Could not request results; {e}")
                except Exception as e:
                    print(f"[ERROR] {e}")
    
    def shutdown(self):
        """Cleanup and shutdown"""
        print("Shutting down...")
        self.running = False
        self.is_detecting = False
        
        if self.detection_thread and self.detection_thread.is_alive():
            self.detection_thread.join()
        
        self.camera.release()
        cv2.destroyAllWindows()
        print("System shutdown complete.")
    
    def run(self):
        """Main run loop"""
        # Start audio worker thread (NOT as daemon)
        audio_thread = threading.Thread(target=self.audio_worker)
        audio_thread.start()
        
        # Give audio thread time to initialize
        time.sleep(0.5)
        
        try:
            # Start listening for voice commands
            self.listen_for_command()
        except KeyboardInterrupt:
            print("\nKeyboard interrupt detected.")
            self.shutdown()
        finally:
            # Ensure audio thread is properly closed
            self.running = False
            audio_thread.join(timeout=2)

if __name__ == "__main__":
    try:
        detector = VoiceControlledDetector()
        detector.run()
    except Exception as e:
        print(f"Error: {e}")