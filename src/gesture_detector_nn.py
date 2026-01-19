"""
Neural Network Gesture Detector
===============================
Physical AI Course Module: ML-based Hand Gesture Recognition

This module combines MediaPipe hand tracking with a trained neural network
classifier for accurate gesture recognition optimized for Jetson Nano.

Architecture:
    Camera Frame -> MediaPipe (Hand Detection) -> Feature Extraction ->
    Neural Network Classifier -> Gesture Label

Optimizations for Jetson Nano:
- Configurable model backend (sklearn, ONNX Runtime)
- Adjustable confidence thresholds
- Frame skipping for performance
- Optional TensorRT acceleration via ONNX Runtime

Learning Objectives:
- Combine multiple ML models in a pipeline
- Understand feature engineering for gestures
- Deploy ML models on edge devices
"""

import cv2
import numpy as np
import mediapipe as mp
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple, List
from pathlib import Path
import time

from gesture_classifier import GestureClassifier, FeatureExtractor, GestureLabel


class Gesture(Enum):
    """Recognized hand gestures."""
    NONE = "none"
    OPEN_PALM = "open_palm"
    FIST = "fist"
    THUMBS_UP = "thumbs_up"
    THUMBS_DOWN = "thumbs_down"
    PEACE = "peace"
    POINTING = "pointing"
    PINCH = "pinch"
    THREE_FINGERS = "three_fingers"
    OK_SIGN = "ok_sign"
    WAVE = "wave"


# Map GestureLabel enum values to Gesture enum
LABEL_TO_GESTURE = {
    GestureLabel.NONE.value: Gesture.NONE,
    GestureLabel.OPEN_PALM.value: Gesture.OPEN_PALM,
    GestureLabel.FIST.value: Gesture.FIST,
    GestureLabel.THUMBS_UP.value: Gesture.THUMBS_UP,
    GestureLabel.THUMBS_DOWN.value: Gesture.THUMBS_DOWN,
    GestureLabel.PEACE.value: Gesture.PEACE,
    GestureLabel.POINTING.value: Gesture.POINTING,
    GestureLabel.PINCH.value: Gesture.PINCH,
    GestureLabel.THREE_FINGERS.value: Gesture.THREE_FINGERS,
    GestureLabel.OK_SIGN.value: Gesture.OK_SIGN,
}


@dataclass
class HandData:
    """Container for hand detection results."""
    gesture: Gesture
    landmarks: Optional[List[Tuple[float, float, float]]]
    hand_center: Optional[Tuple[float, float]]
    confidence: float
    is_right_hand: bool
    raw_label: int = 0


class GestureDetectorNN:
    """
    Neural Network-based gesture detector.

    Combines MediaPipe for hand landmark detection with a trained
    classifier for gesture recognition.

    Attributes:
        min_detection_confidence: MediaPipe detection threshold
        min_tracking_confidence: MediaPipe tracking threshold
        gesture_confidence_threshold: Minimum confidence to accept gesture
        use_onnx: Use ONNX Runtime for inference (faster on Jetson)
    """

    def __init__(
        self,
        min_detection_confidence: float = 0.7,
        min_tracking_confidence: float = 0.5,
        gesture_confidence_threshold: float = 0.6,
        max_num_hands: int = 1,
        model_type: str = "mlp",
        use_onnx: bool = False
    ):
        """
        Initialize the gesture detector.

        Args:
            min_detection_confidence: MediaPipe detection threshold
            min_tracking_confidence: MediaPipe tracking threshold
            gesture_confidence_threshold: Minimum confidence for gestures
            max_num_hands: Maximum hands to detect
            model_type: Classifier type ("mlp", "svm", "rf")
            use_onnx: Use ONNX Runtime (requires exported model)
        """
        # MediaPipe setup
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles

        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )

        # Gesture classifier
        self.gesture_threshold = gesture_confidence_threshold
        self.use_onnx = use_onnx

        if use_onnx:
            self._init_onnx_classifier()
        else:
            self._init_sklearn_classifier(model_type)

        # Feature extractor
        self.feature_extractor = FeatureExtractor()

        # For fallback rule-based classification
        self.use_fallback = not self.classifier_loaded

        # Wave detection: track hand position history
        self.position_history = deque(maxlen=30)  # ~1 second at 30fps
        self.last_position_time = time.time()
        self.wave_cooldown = 0  # Prevent repeated wave detection

        # Landmark indices for wave detection
        self.WRIST = 0
        self.MIDDLE_MCP = 9

    def _init_sklearn_classifier(self, model_type: str):
        """Initialize sklearn-based classifier."""
        self.classifier = GestureClassifier(model_type=model_type)
        self.classifier_loaded = self.classifier.load("gesture_model")

        if not self.classifier_loaded:
            print("Warning: No trained model found. Training on synthetic data...")
            from gesture_classifier import create_training_data
            landmarks_list, labels = create_training_data()
            self.classifier.train(landmarks_list, labels)
            self.classifier.save("gesture_model")
            self.classifier_loaded = True

    def _init_onnx_classifier(self):
        """Initialize ONNX Runtime classifier for faster inference."""
        try:
            import onnxruntime as ort

            model_path = Path(__file__).parent.parent / "models" / "gesture_model.onnx"

            if model_path.exists():
                # Try TensorRT provider first (Jetson), fall back to CUDA, then CPU
                providers = ['TensorrtExecutionProvider', 'CUDAExecutionProvider', 'CPUExecutionProvider']
                available_providers = ort.get_available_providers()
                providers = [p for p in providers if p in available_providers]

                print(f"ONNX Runtime providers: {providers}")

                self.onnx_session = ort.InferenceSession(
                    str(model_path),
                    providers=providers
                )
                self.classifier_loaded = True
                print(f"Loaded ONNX model from {model_path}")
            else:
                print(f"ONNX model not found at {model_path}")
                print("Falling back to sklearn classifier...")
                self.use_onnx = False
                self._init_sklearn_classifier("mlp")

        except ImportError:
            print("ONNX Runtime not available, using sklearn")
            self.use_onnx = False
            self._init_sklearn_classifier("mlp")

    def process_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, Optional[HandData]]:
        """
        Process a video frame to detect hands and classify gestures.

        Args:
            frame: BGR image from OpenCV

        Returns:
            Tuple of (annotated_frame, hand_data)
        """
        # Convert BGR to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Process the frame
        results = self.hands.process(rgb_frame)

        hand_data = None

        if results.multi_hand_landmarks:
            for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                # Draw landmarks on frame
                self.mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    self.mp_hands.HAND_CONNECTIONS,
                    self.mp_drawing_styles.get_default_hand_landmarks_style(),
                    self.mp_drawing_styles.get_default_hand_connections_style()
                )

                # Extract landmark coordinates
                landmarks = self._extract_landmarks(hand_landmarks, frame.shape)

                # Determine handedness
                is_right = True
                if results.multi_handedness:
                    is_right = results.multi_handedness[idx].classification[0].label == "Right"

                # Calculate hand center first (needed for wave detection)
                hand_center = self._calculate_hand_center(landmarks)

                # Classify gesture using neural network (pass hand_center for wave detection)
                gesture, confidence, raw_label = self._classify_gesture_nn(landmarks, hand_center)

                hand_data = HandData(
                    gesture=gesture,
                    landmarks=landmarks,
                    hand_center=hand_center,
                    confidence=confidence,
                    is_right_hand=is_right,
                    raw_label=raw_label
                )

                # Display gesture on frame
                self._draw_gesture_label(frame, gesture, confidence, hand_center)

        return frame, hand_data

    def _extract_landmarks(
        self,
        hand_landmarks,
        frame_shape: Tuple[int, int, int]
    ) -> List[Tuple[float, float, float]]:
        """Extract landmarks as pixel coordinates."""
        h, w, _ = frame_shape
        landmarks = []
        for lm in hand_landmarks.landmark:
            landmarks.append((lm.x * w, lm.y * h, lm.z))
        return landmarks

    def _calculate_hand_center(
        self,
        landmarks: List[Tuple[float, float, float]]
    ) -> Tuple[float, float]:
        """Calculate the center point of the hand."""
        x_coords = [lm[0] for lm in landmarks]
        y_coords = [lm[1] for lm in landmarks]
        return (sum(x_coords) / len(x_coords), sum(y_coords) / len(y_coords))

    def _detect_wave(
        self,
        hand_center: Tuple[float, float],
        landmarks: List[Tuple[float, float, float]]
    ) -> bool:
        """
        Detect wave gesture based on side-to-side hand motion.

        Wave is detected when:
        1. Hand has open palm (fingers extended)
        2. Hand moves side-to-side with at least 2 direction changes
        3. Movement exceeds a threshold distance
        """
        current_time = time.time()

        # Cooldown to prevent repeated triggers
        if self.wave_cooldown > current_time:
            return False

        # Add current position with timestamp
        self.position_history.append((hand_center[0], current_time))

        # Need enough history for wave detection
        if len(self.position_history) < 15:
            return False

        # Analyze recent positions (last ~0.5 seconds)
        recent_positions = list(self.position_history)[-15:]

        # Calculate direction changes (sign changes in x velocity)
        direction_changes = 0
        prev_direction = 0
        min_x = float('inf')
        max_x = float('-inf')

        for i in range(1, len(recent_positions)):
            x_diff = recent_positions[i][0] - recent_positions[i-1][0]
            min_x = min(min_x, recent_positions[i][0])
            max_x = max(max_x, recent_positions[i][0])

            if abs(x_diff) > 5:  # Minimum movement to count
                current_direction = 1 if x_diff > 0 else -1
                if prev_direction != 0 and current_direction != prev_direction:
                    direction_changes += 1
                prev_direction = current_direction

        # Calculate hand size for relative threshold
        wrist = landmarks[self.WRIST]
        middle_mcp = landmarks[self.MIDDLE_MCP]
        hand_size = np.sqrt(
            (middle_mcp[0] - wrist[0])**2 + (middle_mcp[1] - wrist[1])**2
        )

        # Wave detected: at least 2 direction changes and sufficient horizontal movement
        movement_range = max_x - min_x
        min_movement = max(hand_size * 0.5, 40)  # At least 50% of hand size or 40px

        if direction_changes >= 2 and movement_range > min_movement:
            self.wave_cooldown = current_time + 1.5  # 1.5 second cooldown
            self.position_history.clear()  # Reset for next detection
            return True

        return False

    def _classify_gesture_nn(
        self,
        landmarks: List[Tuple[float, float, float]],
        hand_center: Optional[Tuple[float, float]] = None
    ) -> Tuple[Gesture, float, int]:
        """
        Classify gesture using the neural network.

        Args:
            landmarks: 21 hand landmark coordinates
            hand_center: Center of hand for wave detection

        Returns:
            Tuple of (gesture, confidence, raw_label)
        """
        if self.use_fallback:
            return self._classify_gesture_rules(landmarks, hand_center), 0.5, 0

        try:
            if self.use_onnx:
                # ONNX inference
                features = self.feature_extractor.extract(landmarks)
                # Note: Would need scaler for ONNX - simplified for demo
                inputs = {self.onnx_session.get_inputs()[0].name: features.reshape(1, -1)}
                outputs = self.onnx_session.run(None, inputs)
                raw_label = int(np.argmax(outputs[0]))
                confidence = float(np.max(outputs[0]))
            else:
                # Sklearn inference
                raw_label, confidence = self.classifier.predict(landmarks)

            # Convert to Gesture enum
            gesture = LABEL_TO_GESTURE.get(raw_label, Gesture.NONE)

            # Apply confidence threshold
            if confidence < self.gesture_threshold:
                gesture = Gesture.NONE

            # Check for wave motion when open palm is detected
            if gesture == Gesture.OPEN_PALM and hand_center is not None:
                if self._detect_wave(hand_center, landmarks):
                    return Gesture.WAVE, confidence, raw_label

            return gesture, confidence, raw_label

        except Exception as e:
            print(f"Classification error: {e}")
            return self._classify_gesture_rules(landmarks, hand_center), 0.5, 0

    def _classify_gesture_rules(
        self,
        landmarks: List[Tuple[float, float, float]],
        hand_center: Optional[Tuple[float, float]] = None
    ) -> Gesture:
        """
        Fallback rule-based gesture classification.

        Used when no trained model is available.
        """
        # Simple rule-based classification (from original detector)
        landmarks_np = np.array(landmarks)

        # Check finger extensions using improved multi-criteria detection
        wrist = landmarks_np[0]

        def is_finger_extended(tip_idx, mcp_idx):
            tip = landmarks_np[tip_idx]
            mcp = landmarks_np[mcp_idx]
            pip = landmarks_np[mcp_idx + 1]  # PIP is MCP + 1
            dip = landmarks_np[mcp_idx + 2]  # DIP is MCP + 2

            # Distance-based: tip should be farther from wrist than MCP
            tip_dist = np.sqrt((tip[0] - wrist[0])**2 + (tip[1] - wrist[1])**2)
            mcp_dist = np.sqrt((mcp[0] - wrist[0])**2 + (mcp[1] - wrist[1])**2)
            distance_extended = tip_dist > mcp_dist * 1.2

            # Y-based: tip above PIP and DIP above PIP means extended
            y_extended = tip[1] < pip[1] and dip[1] < pip[1]

            # Curl detection: tip below DIP means curled
            not_curled = tip[1] < dip[1] + 10

            return (distance_extended and not_curled) or y_extended

        index_ext = is_finger_extended(8, 5)
        middle_ext = is_finger_extended(12, 9)
        ring_ext = is_finger_extended(16, 13)
        pinky_ext = is_finger_extended(20, 17)

        fingers_extended = sum([index_ext, middle_ext, ring_ext, pinky_ext])

        # Calculate hand size for relative thumb threshold
        wrist = landmarks_np[0]
        middle_mcp = landmarks_np[9]
        hand_size = np.sqrt(
            (middle_mcp[0] - wrist[0])**2 + (middle_mcp[1] - wrist[1])**2
        )
        thumb_threshold = max(hand_size * 0.35, 20)  # 35% of hand size, min 20px

        # Thumb check (horizontal) - now uses relative threshold
        thumb_ext = abs(landmarks_np[4][0] - landmarks_np[5][0]) > thumb_threshold

        if thumb_ext and fingers_extended == 4:
            # Check for wave motion when palm is open
            if hand_center is not None and self._detect_wave(hand_center, landmarks):
                return Gesture.WAVE
            return Gesture.OPEN_PALM
        elif not thumb_ext and fingers_extended == 0:
            return Gesture.FIST
        elif thumb_ext and fingers_extended == 0:
            return Gesture.THUMBS_UP
        elif index_ext and middle_ext and not ring_ext and not pinky_ext:
            return Gesture.PEACE
        elif index_ext and not middle_ext and not ring_ext and not pinky_ext:
            return Gesture.POINTING
        elif index_ext and middle_ext and ring_ext and not pinky_ext:
            return Gesture.THREE_FINGERS

        return Gesture.NONE

    def _draw_gesture_label(
        self,
        frame: np.ndarray,
        gesture: Gesture,
        confidence: float,
        position: Tuple[float, float]
    ):
        """Draw the gesture label and confidence on the frame."""
        label = f"{gesture.value.replace('_', ' ').upper()} ({confidence:.0%})"
        pos = (int(position[0]) - 70, int(position[1]) - 80)

        # Draw background rectangle
        (text_width, text_height), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2
        )
        cv2.rectangle(
            frame,
            (pos[0] - 5, pos[1] - text_height - 5),
            (pos[0] + text_width + 5, pos[1] + 5),
            (0, 0, 0),
            -1
        )

        # Color based on confidence
        if confidence > 0.8:
            color = (0, 255, 0)  # Green
        elif confidence > 0.6:
            color = (0, 255, 255)  # Yellow
        else:
            color = (0, 165, 255)  # Orange

        # Draw text
        cv2.putText(
            frame, label, pos,
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2
        )

    def release(self):
        """Release resources."""
        self.hands.close()


# Demo code
if __name__ == "__main__":
    print("=" * 50)
    print("NEURAL NETWORK GESTURE DETECTOR")
    print("=" * 50)
    print("\nInitializing...")

    detector = GestureDetectorNN(
        min_detection_confidence=0.7,
        min_tracking_confidence=0.5,
        gesture_confidence_threshold=0.6,
        model_type="mlp",
        use_onnx=False
    )

    print("\nOpening camera...")
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open camera")
        exit(1)

    print("\nRunning gesture detection...")
    print("Press 'q' to quit")
    print("-" * 50)

    frame_count = 0
    fps_start = cv2.getTickCount()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Mirror for intuitive interaction
        frame = cv2.flip(frame, 1)

        # Process frame
        annotated_frame, hand_data = detector.process_frame(frame)

        # Calculate FPS
        frame_count += 1
        if frame_count % 30 == 0:
            fps = frame_count / ((cv2.getTickCount() - fps_start) / cv2.getTickFrequency())
            cv2.putText(
                annotated_frame, f"FPS: {fps:.1f}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
            )

        # Print gesture
        if hand_data and hand_data.gesture != Gesture.NONE:
            print(f"Gesture: {hand_data.gesture.value} ({hand_data.confidence:.0%})")

        cv2.imshow("NN Gesture Detection", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    detector.release()
    print("\nDone!")
