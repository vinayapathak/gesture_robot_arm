"""
Gesture Classifier Module
=========================
Physical AI Course Module: Neural Network-based Gesture Classification

This module provides a trained classifier for hand gesture recognition,
offering higher accuracy than rule-based approaches.

Learning Objectives:
- Understand feature engineering from hand landmarks
- Learn about gesture classification using machine learning
- Implement model training and inference pipelines
- Understand model persistence and deployment

Supported Models:
- SVM (Support Vector Machine) - Fast, good for small datasets
- MLP (Multi-Layer Perceptron) - More accurate, handles complex patterns
- RandomForest - Robust, handles noise well
"""

import os
import json
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass
from enum import Enum
import joblib

# Sklearn imports
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, accuracy_score


class GestureLabel(Enum):
    """Extended gesture labels for classification."""
    NONE = 0
    OPEN_PALM = 1      # Stop
    FIST = 2           # Grip
    THUMBS_UP = 3      # Up
    THUMBS_DOWN = 4    # Down
    PEACE = 5          # Wave
    POINTING = 6       # Forward
    PINCH = 7          # Release
    THREE_FINGERS = 8  # Home
    OK_SIGN = 9        # Custom
    ROCK = 10          # Custom


@dataclass
class LandmarkFeatures:
    """
    Feature vector extracted from hand landmarks.

    Features include:
    - Normalized landmark positions (x, y, z) relative to wrist
    - Finger angles and distances
    - Hand orientation
    """
    features: np.ndarray
    label: Optional[int] = None


class FeatureExtractor:
    """
    Extracts meaningful features from MediaPipe hand landmarks.

    This transforms raw landmark coordinates into a feature vector
    suitable for machine learning classifiers.
    """

    # Landmark indices
    WRIST = 0
    THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
    INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
    MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
    RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
    PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

    FINGER_TIPS = [THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP]
    FINGER_MCPS = [THUMB_MCP, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP]

    def __init__(self):
        self.feature_dim = 63 + 15 + 10 + 5  # landmarks + angles + distances + finger states

    def extract(self, landmarks: List[Tuple[float, float, float]]) -> np.ndarray:
        """
        Extract feature vector from hand landmarks.

        Args:
            landmarks: List of 21 (x, y, z) landmark coordinates

        Returns:
            Feature vector as numpy array
        """
        if len(landmarks) != 21:
            raise ValueError(f"Expected 21 landmarks, got {len(landmarks)}")

        landmarks = np.array(landmarks)

        # 1. Normalize landmarks relative to wrist
        wrist = landmarks[self.WRIST]
        normalized = landmarks - wrist

        # Scale by hand size (wrist to middle finger MCP distance)
        hand_size = np.linalg.norm(landmarks[self.MIDDLE_MCP] - wrist)
        if hand_size > 0:
            normalized = normalized / hand_size

        # Flatten normalized landmarks (63 features)
        landmark_features = normalized.flatten()

        # 2. Calculate finger angles (15 features - 3 angles per finger)
        angle_features = self._calculate_finger_angles(landmarks)

        # 3. Calculate inter-finger distances (10 features)
        distance_features = self._calculate_distances(landmarks)

        # 4. Calculate finger extension states (5 features)
        extension_features = self._calculate_finger_extensions(landmarks)

        # Combine all features
        features = np.concatenate([
            landmark_features,
            angle_features,
            distance_features,
            extension_features
        ])

        return features.astype(np.float32)

    def _calculate_finger_angles(self, landmarks: np.ndarray) -> np.ndarray:
        """Calculate bend angles for each finger joint."""
        angles = []

        finger_joints = [
            # Thumb
            [(self.THUMB_CMC, self.THUMB_MCP, self.THUMB_IP),
             (self.THUMB_MCP, self.THUMB_IP, self.THUMB_TIP)],
            # Index
            [(self.INDEX_MCP, self.INDEX_PIP, self.INDEX_DIP),
             (self.INDEX_PIP, self.INDEX_DIP, self.INDEX_TIP)],
            # Middle
            [(self.MIDDLE_MCP, self.MIDDLE_PIP, self.MIDDLE_DIP),
             (self.MIDDLE_PIP, self.MIDDLE_DIP, self.MIDDLE_TIP)],
            # Ring
            [(self.RING_MCP, self.RING_PIP, self.RING_DIP),
             (self.RING_PIP, self.RING_DIP, self.RING_TIP)],
            # Pinky
            [(self.PINKY_MCP, self.PINKY_PIP, self.PINKY_DIP),
             (self.PINKY_PIP, self.PINKY_DIP, self.PINKY_TIP)],
        ]

        for finger in finger_joints:
            for joint in finger:
                angle = self._angle_between_points(
                    landmarks[joint[0]],
                    landmarks[joint[1]],
                    landmarks[joint[2]]
                )
                angles.append(angle)

        # Add wrist-to-MCP angles for each finger
        for mcp in self.FINGER_MCPS:
            angle = self._angle_between_points(
                landmarks[self.WRIST],
                landmarks[mcp],
                landmarks[mcp + 3]  # TIP
            )
            angles.append(angle)

        return np.array(angles)

    def _angle_between_points(self, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
        """Calculate angle at p2 formed by p1-p2-p3."""
        v1 = p1 - p2
        v2 = p3 - p2

        cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
        cos_angle = np.clip(cos_angle, -1, 1)
        return np.arccos(cos_angle)

    def _calculate_distances(self, landmarks: np.ndarray) -> np.ndarray:
        """Calculate distances between fingertips."""
        distances = []

        # Pairwise distances between all fingertips
        for i, tip1 in enumerate(self.FINGER_TIPS):
            for tip2 in self.FINGER_TIPS[i+1:]:
                dist = np.linalg.norm(landmarks[tip1] - landmarks[tip2])
                distances.append(dist)

        return np.array(distances)

    def _calculate_finger_extensions(self, landmarks: np.ndarray) -> np.ndarray:
        """Calculate finger extension ratios (0=bent, 1=extended)."""
        extensions = []

        finger_indices = [
            (self.THUMB_MCP, self.THUMB_TIP),
            (self.INDEX_MCP, self.INDEX_TIP),
            (self.MIDDLE_MCP, self.MIDDLE_TIP),
            (self.RING_MCP, self.RING_TIP),
            (self.PINKY_MCP, self.PINKY_TIP),
        ]

        wrist = landmarks[self.WRIST]

        for mcp, tip in finger_indices:
            # Extension ratio: tip distance from wrist / mcp distance from wrist
            mcp_dist = np.linalg.norm(landmarks[mcp] - wrist)
            tip_dist = np.linalg.norm(landmarks[tip] - wrist)

            if mcp_dist > 0:
                ratio = tip_dist / mcp_dist
            else:
                ratio = 0

            extensions.append(ratio)

        return np.array(extensions)


class GestureClassifier:
    """
    Machine learning classifier for hand gestures.

    Supports multiple classifier backends:
    - SVM: Fast training and inference
    - MLP: Higher accuracy for complex gestures
    - RandomForest: Robust to noise
    """

    MODELS_DIR = Path(__file__).parent.parent / "models"

    def __init__(self, model_type: str = "mlp"):
        """
        Initialize the gesture classifier.

        Args:
            model_type: "svm", "mlp", or "rf" (random forest)
        """
        self.model_type = model_type
        self.feature_extractor = FeatureExtractor()
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.model = None
        self.is_trained = False

        self._init_model()

    def _init_model(self):
        """Initialize the classifier model."""
        if self.model_type == "svm":
            self.model = SVC(
                kernel='rbf',
                C=10,
                gamma='scale',
                probability=True,
                random_state=42
            )
        elif self.model_type == "mlp":
            self.model = MLPClassifier(
                hidden_layer_sizes=(128, 64, 32),
                activation='relu',
                solver='adam',
                max_iter=500,
                random_state=42,
                early_stopping=True,
                validation_fraction=0.1
            )
        elif self.model_type == "rf":
            self.model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=42,
                n_jobs=-1
            )
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

    def train(
        self,
        landmarks_list: List[List[Tuple[float, float, float]]],
        labels: List[int],
        test_size: float = 0.2
    ) -> Dict:
        """
        Train the classifier on labeled landmark data.

        Args:
            landmarks_list: List of landmark sets (each with 21 points)
            labels: Corresponding gesture labels
            test_size: Fraction of data for testing

        Returns:
            Dictionary with training metrics
        """
        print(f"Training {self.model_type.upper()} classifier...")
        print(f"  Samples: {len(landmarks_list)}")
        print(f"  Classes: {len(set(labels))}")

        # Extract features
        features = np.array([
            self.feature_extractor.extract(lm) for lm in landmarks_list
        ])

        # Encode labels
        labels = np.array(labels)
        self.label_encoder.fit(labels)
        encoded_labels = self.label_encoder.transform(labels)

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            features, encoded_labels, test_size=test_size, random_state=42, stratify=encoded_labels
        )

        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        # Train model
        self.model.fit(X_train_scaled, y_train)
        self.is_trained = True

        # Evaluate
        train_acc = accuracy_score(y_train, self.model.predict(X_train_scaled))
        test_acc = accuracy_score(y_test, self.model.predict(X_test_scaled))

        # Cross-validation
        cv_scores = cross_val_score(self.model, X_train_scaled, y_train, cv=5)

        print(f"  Train accuracy: {train_acc:.4f}")
        print(f"  Test accuracy: {test_acc:.4f}")
        print(f"  CV accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

        return {
            "train_accuracy": train_acc,
            "test_accuracy": test_acc,
            "cv_accuracy": cv_scores.mean(),
            "cv_std": cv_scores.std()
        }

    def predict(self, landmarks: List[Tuple[float, float, float]]) -> Tuple[int, float]:
        """
        Predict gesture from landmarks.

        Args:
            landmarks: List of 21 (x, y, z) coordinates

        Returns:
            Tuple of (predicted_label, confidence)
        """
        if not self.is_trained:
            raise RuntimeError("Model not trained. Call train() or load() first.")

        features = self.feature_extractor.extract(landmarks)
        features_scaled = self.scaler.transform(features.reshape(1, -1))

        # Get prediction and probability
        pred = self.model.predict(features_scaled)[0]
        proba = self.model.predict_proba(features_scaled)[0]
        confidence = proba[pred]

        # Decode label
        label = self.label_encoder.inverse_transform([pred])[0]

        return int(label), float(confidence)

    def save(self, name: str = "gesture_model"):
        """Save model to disk."""
        self.MODELS_DIR.mkdir(parents=True, exist_ok=True)

        model_path = self.MODELS_DIR / f"{name}_{self.model_type}.joblib"
        scaler_path = self.MODELS_DIR / f"{name}_scaler.joblib"
        encoder_path = self.MODELS_DIR / f"{name}_encoder.joblib"

        joblib.dump(self.model, model_path)
        joblib.dump(self.scaler, scaler_path)
        joblib.dump(self.label_encoder, encoder_path)

        print(f"Model saved to {model_path}")

    def load(self, name: str = "gesture_model") -> bool:
        """Load model from disk."""
        model_path = self.MODELS_DIR / f"{name}_{self.model_type}.joblib"
        scaler_path = self.MODELS_DIR / f"{name}_scaler.joblib"
        encoder_path = self.MODELS_DIR / f"{name}_encoder.joblib"

        if not all(p.exists() for p in [model_path, scaler_path, encoder_path]):
            print(f"Model files not found in {self.MODELS_DIR}")
            return False

        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)
        self.label_encoder = joblib.load(encoder_path)
        self.is_trained = True

        print(f"Model loaded from {model_path}")
        return True


def create_training_data() -> Tuple[List, List]:
    """
    Generate synthetic training data for gestures.

    This creates approximate landmark positions matching MediaPipe's output
    (pixel coordinates in a 640x480 frame, with y increasing downward).
    """
    landmarks_list = []
    labels = []

    # MediaPipe coordinate system:
    # - x: 0-640 (left to right)
    # - y: 0-480 (top to bottom, so fingers UP means LOWER y values)
    # - z: depth (negative = closer to camera)

    def create_hand(finger_states: List[float], thumb_state: float,
                    thumb_up: bool = False, thumb_down: bool = False) -> List[Tuple]:
        """
        Create hand landmarks based on finger extension states.

        Args:
            finger_states: [index, middle, ring, pinky] extension (0=bent, 1=extended)
            thumb_state: thumb extension (0-1)
            thumb_up: If True, orient thumb pointing up
            thumb_down: If True, orient thumb pointing down
        """
        # Base position (center of frame)
        cx, cy = 320, 300
        scale = 100  # Hand size in pixels

        landmarks = [(0.0, 0.0, 0.0)] * 21

        # Wrist at base
        landmarks[0] = (cx, cy + scale * 0.8, 0)

        # Palm landmarks (MCP joints form the base of fingers)
        # Thumb CMC, MCP
        landmarks[1] = (cx - scale * 0.4, cy + scale * 0.5, 0)  # CMC
        landmarks[2] = (cx - scale * 0.5, cy + scale * 0.3, 0)  # MCP

        # Finger MCP positions (knuckles)
        landmarks[5] = (cx - scale * 0.25, cy + scale * 0.1, 0)   # Index MCP
        landmarks[9] = (cx - scale * 0.05, cy, 0)                  # Middle MCP
        landmarks[13] = (cx + scale * 0.15, cy + scale * 0.1, 0)  # Ring MCP
        landmarks[17] = (cx + scale * 0.35, cy + scale * 0.25, 0) # Pinky MCP

        # Thumb - special handling for thumbs up/down
        if thumb_up and thumb_state > 0.5:
            # Thumb pointing UP (y decreases)
            landmarks[3] = (cx - scale * 0.55, cy + scale * 0.1, 0)   # IP
            landmarks[4] = (cx - scale * 0.55, cy - scale * 0.2, 0)   # TIP (above wrist)
        elif thumb_down and thumb_state > 0.5:
            # Thumb pointing DOWN (y increases)
            landmarks[3] = (cx - scale * 0.55, cy + scale * 0.5, 0)   # IP
            landmarks[4] = (cx - scale * 0.55, cy + scale * 0.8, 0)   # TIP (below wrist)
        elif thumb_state > 0.5:
            # Thumb extended sideways
            landmarks[3] = (cx - scale * 0.65, cy + scale * 0.25, 0)  # IP
            landmarks[4] = (cx - scale * 0.8, cy + scale * 0.2, 0)    # TIP
        else:
            # Thumb bent/closed
            landmarks[3] = (cx - scale * 0.45, cy + scale * 0.35, 0)  # IP
            landmarks[4] = (cx - scale * 0.35, cy + scale * 0.4, 0)   # TIP (curled in)

        # Generate finger landmarks
        finger_data = [
            (5, finger_states[0], -0.25),   # Index
            (9, finger_states[1], -0.05),   # Middle
            (13, finger_states[2], 0.15),   # Ring
            (17, finger_states[3], 0.35),   # Pinky
        ]

        for mcp_idx, ext, x_offset in finger_data:
            mcp_x = cx + scale * x_offset
            mcp_y = landmarks[mcp_idx][1]

            pip_idx = mcp_idx + 1
            dip_idx = mcp_idx + 2
            tip_idx = mcp_idx + 3

            if ext > 0.5:  # Extended - tips go UP (lower y)
                landmarks[pip_idx] = (mcp_x, mcp_y - scale * 0.25, 0)
                landmarks[dip_idx] = (mcp_x, mcp_y - scale * 0.45, 0)
                landmarks[tip_idx] = (mcp_x, mcp_y - scale * 0.65, 0)
            else:  # Bent/curled - tips curl toward palm
                landmarks[pip_idx] = (mcp_x, mcp_y - scale * 0.1, 0.02)
                landmarks[dip_idx] = (mcp_x + scale * 0.05, mcp_y, 0.04)
                landmarks[tip_idx] = (mcp_x + scale * 0.08, mcp_y + scale * 0.1, 0.03)

        # Add noise for variety
        noisy_landmarks = []
        for x, y, z in landmarks:
            noise_x = np.random.normal(0, scale * 0.03)
            noise_y = np.random.normal(0, scale * 0.03)
            noise_z = np.random.normal(0, 0.01)
            noisy_landmarks.append((x + noise_x, y + noise_y, z + noise_z))

        return noisy_landmarks

    # Generate samples for each gesture
    samples_per_gesture = 150  # More samples for better training

    # OPEN_PALM: All fingers extended, thumb out
    for _ in range(samples_per_gesture):
        lm = create_hand([1, 1, 1, 1], 1)
        landmarks_list.append(lm)
        labels.append(GestureLabel.OPEN_PALM.value)

    # FIST: All fingers closed, thumb tucked
    for _ in range(samples_per_gesture):
        lm = create_hand([0, 0, 0, 0], 0)
        landmarks_list.append(lm)
        labels.append(GestureLabel.FIST.value)

    # THUMBS_UP: Only thumb extended UPWARD, fingers closed
    for _ in range(samples_per_gesture):
        lm = create_hand([0, 0, 0, 0], 1, thumb_up=True)
        landmarks_list.append(lm)
        labels.append(GestureLabel.THUMBS_UP.value)

    # THUMBS_DOWN: Only thumb extended DOWNWARD, fingers closed
    for _ in range(samples_per_gesture):
        lm = create_hand([0, 0, 0, 0], 1, thumb_down=True)
        landmarks_list.append(lm)
        labels.append(GestureLabel.THUMBS_DOWN.value)

    # PEACE: Index and middle extended (V sign)
    for _ in range(samples_per_gesture):
        lm = create_hand([1, 1, 0, 0], 0)
        landmarks_list.append(lm)
        labels.append(GestureLabel.PEACE.value)

    # POINTING: Only index extended
    for _ in range(samples_per_gesture):
        lm = create_hand([1, 0, 0, 0], 0)
        landmarks_list.append(lm)
        labels.append(GestureLabel.POINTING.value)

    # THREE_FINGERS: Index, middle, ring extended
    for _ in range(samples_per_gesture):
        lm = create_hand([1, 1, 1, 0], 0)
        landmarks_list.append(lm)
        labels.append(GestureLabel.THREE_FINGERS.value)

    # PINCH: Thumb and index close together, others closed
    for _ in range(samples_per_gesture):
        lm = create_hand([0.3, 0, 0, 0], 0.3)
        landmarks_list.append(lm)
        labels.append(GestureLabel.PINCH.value)

    # OK_SIGN: Thumb and index form circle, others extended
    for _ in range(samples_per_gesture):
        lm = create_hand([0.2, 1, 1, 1], 0.2)
        landmarks_list.append(lm)
        labels.append(GestureLabel.OK_SIGN.value)

    return landmarks_list, labels


# Training and testing
if __name__ == "__main__":
    print("=" * 50)
    print("GESTURE CLASSIFIER TRAINING")
    print("=" * 50)

    # Generate training data
    print("\nGenerating synthetic training data...")
    landmarks_list, labels = create_training_data()

    # Train classifier
    print("\n" + "-" * 50)
    classifier = GestureClassifier(model_type="mlp")
    metrics = classifier.train(landmarks_list, labels)

    # Save model
    print("\n" + "-" * 50)
    classifier.save("gesture_model")

    # Test prediction
    print("\n" + "-" * 50)
    print("Testing predictions...")

    test_cases = [
        ("OPEN_PALM", [[1, 1, 1, 1], 1]),
        ("FIST", [[0, 0, 0, 0], 0]),
        ("POINTING", [[1, 0, 0, 0], 0]),
        ("PEACE", [[1, 1, 0, 0], 0]),
    ]

    for name, (fingers, thumb) in test_cases:
        # Generate test sample
        test_landmarks = []
        for i in range(21):
            test_landmarks.append((
                np.random.normal(0, 0.1),
                np.random.normal(-0.1 * i, 0.1),
                np.random.normal(0, 0.05)
            ))

        label, confidence = classifier.predict(test_landmarks)
        print(f"  {name}: Predicted {GestureLabel(label).name} ({confidence:.2f})")

    print("\n" + "=" * 50)
    print("Training complete!")
    print(f"Model saved to: {classifier.MODELS_DIR}")
