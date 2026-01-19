"""
Gesture Detector Module
=======================
Physical AI Course Module: Hand Gesture Recognition

This module uses Google's MediaPipe to detect hand landmarks and classify
gestures in real-time using a standard webcam.

Learning Objectives:
- Understand MediaPipe's hand landmark model (21 keypoints)
- Learn gesture classification using landmark positions
- Implement confidence-based gesture confirmation

MediaPipe Hand Landmarks:
    0: WRIST
    1-4: THUMB (CMC, MCP, IP, TIP)
    5-8: INDEX (MCP, PIP, DIP, TIP)
    9-12: MIDDLE (MCP, PIP, DIP, TIP)
    13-16: RING (MCP, PIP, DIP, TIP)
    17-20: PINKY (MCP, PIP, DIP, TIP)
"""

import cv2
import mediapipe as mp
import numpy as np
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple, List
import time


class Gesture(Enum):
    """Enumeration of recognized hand gestures."""
    NONE = "none"
    OPEN_PALM = "open_palm"          # All fingers extended
    FIST = "fist"                     # All fingers closed
    THUMBS_UP = "thumbs_up"           # Thumb up, others closed
    THUMBS_DOWN = "thumbs_down"       # Thumb down, others closed
    PEACE = "peace"                   # Index and middle extended (V sign)
    POINTING = "pointing"             # Only index finger extended
    PINCH = "pinch"                   # Thumb and index close together
    THREE_FINGERS = "three_fingers"   # Index, middle, ring extended
    WAVE = "wave"                     # Hand waving side-to-side motion


@dataclass
class HandData:
    """Container for hand detection results."""
    gesture: Gesture
    landmarks: Optional[List[Tuple[float, float, float]]]
    hand_center: Optional[Tuple[float, float]]
    confidence: float
    is_right_hand: bool


class GestureDetector:
    """
    Real-time hand gesture detection using MediaPipe.

    This class processes video frames to detect hands and classify
    gestures based on finger positions relative to each other.

    Attributes:
        min_detection_confidence: Minimum confidence for hand detection
        min_tracking_confidence: Minimum confidence for landmark tracking
    """

    # Landmark indices for easy reference
    WRIST = 0
    THUMB_TIP = 4
    INDEX_TIP = 8
    MIDDLE_TIP = 12
    RING_TIP = 16
    PINKY_TIP = 20

    # MCP (knuckle) landmarks
    THUMB_MCP = 2
    INDEX_MCP = 5
    MIDDLE_MCP = 9
    RING_MCP = 13
    PINKY_MCP = 17

    # PIP (proximal interphalangeal) landmarks - middle joint of finger
    INDEX_PIP = 6
    MIDDLE_PIP = 10
    RING_PIP = 14
    PINKY_PIP = 18

    # DIP (distal interphalangeal) landmarks - joint closest to tip
    INDEX_DIP = 7
    MIDDLE_DIP = 11
    RING_DIP = 15
    PINKY_DIP = 19

    def __init__(
        self,
        min_detection_confidence: float = 0.7,
        min_tracking_confidence: float = 0.5,
        max_num_hands: int = 1
    ):
        """
        Initialize the gesture detector.

        Args:
            min_detection_confidence: Detection threshold (0.0-1.0)
            min_tracking_confidence: Tracking threshold (0.0-1.0)
            max_num_hands: Maximum hands to detect simultaneously
        """
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles

        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )

        # Wave detection: track hand position history
        self.position_history = deque(maxlen=30)  # ~1 second at 30fps
        self.last_position_time = time.time()
        self.wave_cooldown = 0  # Prevent repeated wave detection

    def process_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, Optional[HandData]]:
        """
        Process a video frame to detect hands and gestures.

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

                # Classify gesture (pass hand_center for wave detection)
                gesture = self._classify_gesture(landmarks, hand_center)

                # Get detection confidence
                confidence = 1.0
                if results.multi_handedness:
                    confidence = results.multi_handedness[idx].classification[0].score

                hand_data = HandData(
                    gesture=gesture,
                    landmarks=landmarks,
                    hand_center=hand_center,
                    confidence=confidence,
                    is_right_hand=is_right
                )

                # Display gesture on frame
                self._draw_gesture_label(frame, gesture, hand_center)

        return frame, hand_data

    def _extract_landmarks(
        self,
        hand_landmarks,
        frame_shape: Tuple[int, int, int]
    ) -> List[Tuple[float, float, float]]:
        """Extract normalized landmarks as pixel coordinates."""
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

    def _is_finger_extended(
        self,
        landmarks: List[Tuple[float, float, float]],
        finger_tip: int,
        finger_mcp: int
    ) -> bool:
        """
        Check if a finger is extended using multiple criteria for robustness.

        A finger is considered extended if:
        1. The tip is farther from wrist than MCP (distance-based)
        2. The tip is above the PIP joint (y-based check for curl)
        """
        tip = landmarks[finger_tip]
        mcp = landmarks[finger_mcp]
        pip = landmarks[finger_mcp + 1]  # PIP is always MCP + 1
        dip = landmarks[finger_mcp + 2]  # DIP is always MCP + 2
        wrist = landmarks[self.WRIST]

        # Method 1: Distance-based - tip should be farther from wrist than MCP
        tip_dist = np.sqrt((tip[0] - wrist[0])**2 + (tip[1] - wrist[1])**2)
        mcp_dist = np.sqrt((mcp[0] - wrist[0])**2 + (mcp[1] - wrist[1])**2)
        distance_extended = tip_dist > mcp_dist * 1.2  # Tip should be 20% farther

        # Method 2: Y-coordinate based - for upright hand, tip above PIP means extended
        # Also check DIP is above PIP (finger not curled)
        y_extended = tip[1] < pip[1] and dip[1] < pip[1]

        # Method 3: Curl detection - if tip is below DIP, finger is definitely curled
        not_curled = tip[1] < dip[1] + 10  # Small tolerance

        # Finger is extended if distance check passes AND not curled
        # OR if y-based check strongly indicates extension
        return (distance_extended and not_curled) or y_extended

    def _is_thumb_extended(
        self,
        landmarks: List[Tuple[float, float, float]]
    ) -> bool:
        """Check if thumb is extended (special case due to orientation)."""
        thumb_tip = landmarks[self.THUMB_TIP]
        thumb_mcp = landmarks[self.THUMB_MCP]
        index_mcp = landmarks[self.INDEX_MCP]
        wrist = landmarks[self.WRIST]

        # Calculate hand size for relative threshold (wrist to middle MCP distance)
        middle_mcp = landmarks[self.MIDDLE_MCP]
        hand_size = np.sqrt(
            (middle_mcp[0] - wrist[0])**2 + (middle_mcp[1] - wrist[1])**2
        )

        # Thumb is extended if tip is far from index MCP (horizontally)
        # Use 35% of hand size as threshold instead of fixed pixel value
        distance = abs(thumb_tip[0] - index_mcp[0])
        threshold = max(hand_size * 0.35, 20)  # Min 20px to handle very small hands
        return distance > threshold

    def _get_pinch_distance(
        self,
        landmarks: List[Tuple[float, float, float]]
    ) -> float:
        """Calculate distance between thumb tip and index tip."""
        thumb = landmarks[self.THUMB_TIP]
        index = landmarks[self.INDEX_TIP]
        return np.sqrt((thumb[0] - index[0])**2 + (thumb[1] - index[1])**2)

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

    def _classify_gesture(
        self,
        landmarks: List[Tuple[float, float, float]],
        hand_center: Optional[Tuple[float, float]] = None
    ) -> Gesture:
        """
        Classify the hand gesture based on finger positions.

        This uses a rule-based approach comparing finger tip positions
        to their respective MCP (knuckle) joints.
        """
        # Check each finger's extension state
        thumb_extended = self._is_thumb_extended(landmarks)
        index_extended = self._is_finger_extended(
            landmarks, self.INDEX_TIP, self.INDEX_MCP
        )
        middle_extended = self._is_finger_extended(
            landmarks, self.MIDDLE_TIP, self.MIDDLE_MCP
        )
        ring_extended = self._is_finger_extended(
            landmarks, self.RING_TIP, self.RING_MCP
        )
        pinky_extended = self._is_finger_extended(
            landmarks, self.PINKY_TIP, self.PINKY_MCP
        )

        # Check for pinch (thumb and index close together)
        pinch_distance = self._get_pinch_distance(landmarks)
        if pinch_distance < 30:
            return Gesture.PINCH

        # Count extended fingers (excluding thumb)
        fingers_extended = sum([
            index_extended, middle_extended, ring_extended, pinky_extended
        ])

        # Classify based on finger states

        # OPEN_PALM or WAVE: All fingers extended
        if thumb_extended and fingers_extended == 4:
            # Check for wave motion when palm is open
            if hand_center is not None and self._detect_wave(hand_center, landmarks):
                return Gesture.WAVE
            return Gesture.OPEN_PALM

        # FIST: No fingers extended
        if not thumb_extended and fingers_extended == 0:
            return Gesture.FIST

        # THUMBS_UP: Only thumb extended, hand oriented up
        if thumb_extended and fingers_extended == 0:
            thumb_tip = landmarks[self.THUMB_TIP]
            wrist = landmarks[self.WRIST]
            if thumb_tip[1] < wrist[1]:  # Thumb above wrist
                return Gesture.THUMBS_UP
            else:
                return Gesture.THUMBS_DOWN

        # PEACE: Index and middle extended
        if index_extended and middle_extended and not ring_extended and not pinky_extended:
            return Gesture.PEACE

        # POINTING: Only index extended
        if index_extended and not middle_extended and not ring_extended and not pinky_extended:
            return Gesture.POINTING

        # THREE_FINGERS: Index, middle, ring extended
        if index_extended and middle_extended and ring_extended and not pinky_extended:
            return Gesture.THREE_FINGERS

        return Gesture.NONE

    def _draw_gesture_label(
        self,
        frame: np.ndarray,
        gesture: Gesture,
        position: Tuple[float, float]
    ):
        """Draw the gesture label on the frame."""
        label = gesture.value.replace("_", " ").upper()
        pos = (int(position[0]) - 50, int(position[1]) - 80)

        # Draw background rectangle
        (text_width, text_height), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2
        )
        cv2.rectangle(
            frame,
            (pos[0] - 5, pos[1] - text_height - 5),
            (pos[0] + text_width + 5, pos[1] + 5),
            (0, 0, 0),
            -1
        )

        # Draw text
        cv2.putText(
            frame, label, pos,
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
        )

    def release(self):
        """Release MediaPipe resources."""
        self.hands.close()


# Demo code for standalone testing
if __name__ == "__main__":
    print("Starting Gesture Detection Demo...")
    print("Press 'q' to quit")

    detector = GestureDetector()
    cap = cv2.VideoCapture(0)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Mirror the frame for intuitive interaction
        frame = cv2.flip(frame, 1)

        # Process frame
        annotated_frame, hand_data = detector.process_frame(frame)

        if hand_data:
            print(f"Gesture: {hand_data.gesture.value}, Confidence: {hand_data.confidence:.2f}")

        cv2.imshow("Gesture Detection", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    detector.release()
