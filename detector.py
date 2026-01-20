"""
Object Detection Module
Handles YOLO detection and position estimation
"""

import cv2
import numpy as np
from ultralytics import YOLO
import config

class ObjectDetector:
    def __init__(self, model_path=config.YOLO_MODEL):
        """Initialize YOLO detector"""
        print(f"Loading {model_path}...")
        self.model = YOLO(model_path)
        self.confidence_threshold = config.CONFIDENCE_THRESHOLD
        print("Detector initialized.")
    
    def get_position(self, bbox, frame_width, frame_height):
        """
        Determine object position relative to user
        
        Args:
            bbox: [x1, y1, x2, y2] bounding box coordinates
            frame_width: Width of the frame
            frame_height: Height of the frame
            
        Returns:
            str: Position description (e.g., "to your left")
        """
        x_center = (bbox[0] + bbox[2]) / 2
        
        # Determine horizontal position
        if x_center < frame_width * config.LEFT_THRESHOLD:
            horizontal = "to your left"
        elif x_center > frame_width * config.RIGHT_THRESHOLD:
            horizontal = "to your right"
        else:
            horizontal = "in front of you"
        
        return horizontal
    
    def detect(self, frame):
        """
        Run object detection on a frame
        
        Args:
            frame: Input image frame
            
        Returns:
            list: List of tuples (label, position, confidence, bbox)
        """
        results = self.model(frame, verbose=False)
        detections = []
        
        frame_height, frame_width = frame.shape[:2]
        
        for result in results:
            boxes = result.boxes
            for box in boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                bbox = box.xyxy[0].cpu().numpy()
                
                if conf > self.confidence_threshold:
                    label = self.model.names[cls]
                    position = self.get_position(bbox, frame_width, frame_height)
                    detections.append((label, position, conf, bbox))
        
        return detections, results
    
    def group_detections(self, detections):
        """
        Group similar detections to avoid repetition
        
        Args:
            detections: List of (label, position, confidence, bbox) tuples
            
        Returns:
            dict: Grouped detections {(label, position): confidence}
        """
        unique_detections = {}
        for label, position, conf, bbox in detections:
            key = (label, position)
            if key not in unique_detections or conf > unique_detections[key]:
                unique_detections[key] = conf
        
        return unique_detections
    
    def generate_feedback(self, detections):
        """
        Generate natural language feedback from detections
        
        Args:
            detections: List of detection tuples
            
        Returns:
            str: Audio feedback message
        """
        if not detections:
            return "No objects detected."
        
        grouped = self.group_detections(detections)
        
        feedback_parts = []
        for (label, position), conf in grouped.items():
            article = "An" if label[0].lower() in 'aeiou' else "A"
            feedback_parts.append(f"{article} {label} is detected {position}")
        
        return ". ".join(feedback_parts) + "."
    
    def annotate_frame(self, frame, results):
        """
        Draw bounding boxes on frame
        
        Args:
            frame: Input frame
            results: YOLO results
            
        Returns:
            numpy.ndarray: Annotated frame
        """
        for result in results:
            annotated = result.plot()
        return annotated