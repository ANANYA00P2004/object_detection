"""
Voice-Controlled Object Detection System (Modular Version)
Main application file with separated modules
"""

import cv2
import time
import threading
import config
from detector import ObjectDetector
from audio_handler import AudioHandler

class VoiceControlledSystem:
    def __init__(self):
        """Initialize the voice-controlled detection system"""
        print("=" * 50)
        print("Voice-Controlled Object Detection System")
        print("=" * 50)
        
        # Initialize components
        self.detector = ObjectDetector()
        self.audio = AudioHandler()
        
        # System state
        self.is_detecting = False
        self.running = True
        self.detection_thread = None
        
        # Initialize camera
        self.camera = cv2.VideoCapture(config.CAMERA_INDEX)
        if not self.camera.isOpened():
            raise Exception(f"Could not open camera at index {config.CAMERA_INDEX}")
        
        # Set camera properties (optional - improves performance)
        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        print("System ready!")
        self.audio.speak("System ready. Say 'Start object detection' to begin.")
    
    def detection_loop(self):
        """Continuous detection loop (runs in separate thread)"""
        print("Detection loop started.")
        
        while self.is_detecting:
            # Capture frame
            ret, frame = self.camera.read()
            if not ret:
                print("Failed to capture frame")
                break
            
            # Run detection
            detections, results = self.detector.detect(frame)
            
            # Generate and speak feedback
            feedback = self.detector.generate_feedback(detections)
            self.audio.speak(feedback)
            
            # Optional: Display annotated frame
            annotated = self.detector.annotate_frame(frame, results)
            cv2.imshow('Object Detection', annotated)
            
            # Check for manual exit (press 'q')
            if cv2.waitKey(1) & 0xFF == ord('q'):
                self.is_detecting = False
                self.audio.speak("Detection stopped via keyboard.")
                break
            
            # Wait for configured interval
            time.sleep(config.DETECTION_INTERVAL)
        
        print("Detection loop ended.")
    
    def start_detection(self):
        """Start the detection thread"""
        if not self.is_detecting:
            self.is_detecting = True
            self.audio.speak("Starting object detection.")
            self.detection_thread = threading.Thread(target=self.detection_loop)
            self.detection_thread.start()
        else:
            self.audio.speak("Detection is already running.")
    
    def stop_detection(self):
        """Stop the detection thread"""
        if self.is_detecting:
            self.is_detecting = False
            self.audio.speak("Stopping object detection.")
            if self.detection_thread and self.detection_thread.is_alive():
                self.detection_thread.join()
        else:
            self.audio.speak("Detection is not currently running.")
    
    def voice_command_loop(self):
        """Main loop for listening to voice commands"""
        # Calibrate for ambient noise
        self.audio.adjust_for_noise()
        
        print("\nListening for voice commands...")
        print("Commands:")
        print("  - 'Start object detection' - Begin detection")
        print("  - 'Stop detecting' - Stop detection")
        print("  - 'Exit' - Shutdown system")
        print("-" * 50)
        
        while self.running:
            print("\n[Listening...]")
            command = self.audio.listen()
            
            if command is None:
                continue
            
            # Check for start command
            if self.audio.check_command(command, config.START_COMMANDS):
                self.start_detection()
            
            # Check for stop command
            elif self.audio.check_command(command, config.STOP_COMMANDS):
                self.stop_detection()
            
            # Check for exit command
            elif self.audio.check_command(command, config.EXIT_COMMANDS):
                self.audio.speak("Shutting down system. Goodbye!")
                self.shutdown()
                break
            
            else:
                print(f"[INFO] Unknown command: '{command}'")
                self.audio.speak("Command not recognized. Please try again.")
    
    def shutdown(self):
        """Clean shutdown of all components"""
        print("\nInitiating shutdown...")
        
        # Stop detection if running
        self.running = False
        self.is_detecting = False
        
        # Wait for detection thread
        if self.detection_thread and self.detection_thread.is_alive():
            print("Waiting for detection thread...")
            self.detection_thread.join(timeout=3)
        
        # Release camera
        self.camera.release()
        cv2.destroyAllWindows()
        
        # Shutdown audio
        self.audio.shutdown()
        
        print("Shutdown complete.")
    
    def run(self):
        """Main entry point"""
        try:
            self.voice_command_loop()
        except KeyboardInterrupt:
            print("\n\nKeyboard interrupt detected.")
            self.audio.speak("System interrupted.")
            self.shutdown()
        except Exception as e:
            print(f"\nUnexpected error: {e}")
            self.audio.speak("An error occurred. Shutting down.")
            self.shutdown()

def main():
    """Application entry point"""
    try:
        system = VoiceControlledSystem()
        system.run()
    except Exception as e:
        print(f"Failed to initialize system: {e}")
        print("\nPlease check:")
        print("  1. Camera is connected and accessible")
        print("  2. Microphone is connected and working")
        print("  3. All dependencies are installed")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())