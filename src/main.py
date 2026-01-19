#!/usr/bin/env python3
"""
Gesture-Controlled Robot Arm - Main Application
================================================
Physical AI Course Module

This is the main entry point that integrates hand gesture detection
with robot arm control, creating an intuitive human-robot interface.

Learning Objectives:
- Understand state machine design for HRI (Human-Robot Interaction)
- Implement gesture confirmation with temporal filtering
- Map human gestures to robot actions
- Handle real-time control loops

Architecture:
    Camera --> GestureDetector --> GestureMapper --> RobotController
                                        |
                                  ConfirmationTimer
                                        |
                                  ActionExecutor
"""

import cv2
import time
import yaml
import argparse
from pathlib import Path
from typing import Dict, Callable, Optional
from dataclasses import dataclass

# Local imports - support both rule-based and NN-based detectors
try:
    from gesture_detector_nn import GestureDetectorNN, Gesture, HandData
    NN_AVAILABLE = True
except ImportError:
    NN_AVAILABLE = False

from gesture_detector import GestureDetector, Gesture, HandData
from robot_controller import RobotController, JointAngles, Position


@dataclass
class GestureState:
    """Tracks the current gesture state for confirmation logic."""
    current_gesture: Gesture = Gesture.NONE
    start_time: float = 0.0
    confirmed: bool = False
    cooldown_until: float = 0.0


class GestureRobotController:
    """
    Main controller that maps gestures to robot actions.

    Implements a confirmation system where gestures must be held
    for a specified duration before triggering robot actions.

    Attributes:
        confirmation_time: Seconds to hold gesture before action
        cooldown_time: Seconds between consecutive actions
    """

    def __init__(
        self,
        robot_ip: str = "10.10.21.240",
        robot_port: int = 9000,
        camera_index: int = 0,
        confirmation_time: float = 1.5,
        cooldown_time: float = 2.0,
        simulation_mode: bool = False,
        config_path: Optional[str] = None,
        use_nn_detector: bool = True
    ):
        """
        Initialize the gesture-controlled robot system.

        Args:
            robot_ip: IP address of myCobot Pi server
            robot_port: Server port (default: 9000)
            camera_index: Camera device index
            confirmation_time: Gesture hold time for confirmation
            cooldown_time: Time between actions
            simulation_mode: Run without physical robot
            config_path: Path to YAML config file
            use_nn_detector: Use neural network detector (more accurate)
        """
        self.confirmation_time = confirmation_time
        self.cooldown_time = cooldown_time
        self.simulation_mode = simulation_mode

        # Load configuration if provided
        self.config = self._load_config(config_path) if config_path else {}

        # Initialize gesture detector
        print("Initializing Gesture Detector...")
        if use_nn_detector and NN_AVAILABLE:
            print("  Using Neural Network detector (optimized for Jetson)")
            self.detector = GestureDetectorNN(
                min_detection_confidence=self.config.get("detection_confidence", 0.7),
                min_tracking_confidence=self.config.get("tracking_confidence", 0.5),
                gesture_confidence_threshold=0.6,
                model_type="mlp"
            )
        else:
            print("  Using rule-based detector")
            self.detector = GestureDetector(
                min_detection_confidence=self.config.get("detection_confidence", 0.7),
                min_tracking_confidence=self.config.get("tracking_confidence", 0.5)
            )

        print("Initializing Robot Controller...")
        self.robot = RobotController(
            ip=robot_ip,
            port=robot_port,
            simulation_mode=simulation_mode
        )

        # Initialize camera
        print(f"Opening camera {camera_index}...")
        self.camera = cv2.VideoCapture(camera_index)
        if not self.camera.isOpened():
            raise RuntimeError(f"Failed to open camera {camera_index}")

        # Set camera resolution
        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        # State tracking
        self.gesture_state = GestureState()
        self.running = False

        # Setup gesture-to-action mapping
        self._setup_gesture_actions()

        print("System initialized successfully!")

    def _load_config(self, config_path: str) -> dict:
        """Load configuration from YAML file."""
        try:
            with open(config_path, 'r') as f:
                return yaml.safe_load(f)
        except Exception as e:
            print(f"Warning: Could not load config: {e}")
            return {}

    def _setup_gesture_actions(self):
        """
        Define the mapping between gestures and robot actions.

        This is where you customize what each gesture does!
        Each entry maps a Gesture enum to a callable action.
        """
        self.gesture_actions: Dict[Gesture, Callable] = {
            Gesture.OPEN_PALM: self._action_stop,
            Gesture.FIST: self._action_close_gripper,
            Gesture.THUMBS_UP: self._action_move_up,
            Gesture.THUMBS_DOWN: self._action_move_down,
            Gesture.PEACE: self._action_peace,
            Gesture.POINTING: self._action_move_forward,
            Gesture.PINCH: self._action_open_gripper,
            Gesture.THREE_FINGERS: self._action_go_home,
            Gesture.WAVE: self._action_wave,
        }

        # Action descriptions for UI
        self.action_descriptions: Dict[Gesture, str] = {
            Gesture.OPEN_PALM: "STOP - Emergency halt",
            Gesture.FIST: "GRIP - Close gripper",
            Gesture.THUMBS_UP: "UP - Move arm up",
            Gesture.THUMBS_DOWN: "DOWN - Move arm down",
            Gesture.PEACE: "PEACE - Victory sign",
            Gesture.POINTING: "FORWARD - Move arm forward",
            Gesture.PINCH: "RELEASE - Open gripper",
            Gesture.THREE_FINGERS: "HOME - Return to home position",
            Gesture.WAVE: "WAVE - Hand waving motion",
        }

    # ==================== Robot Actions ====================

    def _action_stop(self):
        """Emergency stop action."""
        print("ACTION: Emergency Stop")
        self.robot.stop()

    def _action_move_up(self):
        """Move arm upward."""
        print("ACTION: Moving Up")
        self.robot.move_relative(dz=30)

    def _action_move_down(self):
        """Move arm downward."""
        print("ACTION: Moving Down")
        self.robot.move_relative(dz=-30)

    def _action_move_forward(self):
        """Move arm forward."""
        print("ACTION: Moving Forward")
        self.robot.move_relative(dx=30)

    def _action_close_gripper(self):
        """Close the gripper."""
        print("ACTION: Closing Gripper")
        self.robot.gripper_close()

    def _action_open_gripper(self):
        """Open the gripper."""
        print("ACTION: Opening Gripper")
        self.robot.gripper_open()

    def _action_peace(self):
        """Peace sign detected."""
        print("ACTION: Peace Sign")
        self.robot.led_blue()

    def _action_wave(self):
        """Perform wave gesture."""
        print("ACTION: Waving")
        self.robot.wave(cycles=2)

    def _action_go_home(self):
        """Return to home position."""
        print("ACTION: Going Home")
        self.robot.go_home()

    # ==================== Main Control Loop ====================

    def _update_gesture_state(self, gesture: Gesture) -> bool:
        """
        Update gesture state and check for confirmation.

        Implements temporal filtering to prevent accidental triggers.

        Args:
            gesture: Currently detected gesture

        Returns:
            True if gesture is confirmed and action should execute
        """
        current_time = time.time()

        # Check if we're in cooldown period
        if current_time < self.gesture_state.cooldown_until:
            return False

        # Same gesture as before?
        if gesture == self.gesture_state.current_gesture:
            # Check if we've held long enough
            if not self.gesture_state.confirmed:
                hold_time = current_time - self.gesture_state.start_time
                if hold_time >= self.confirmation_time:
                    self.gesture_state.confirmed = True
                    return True
        else:
            # New gesture detected - reset state
            self.gesture_state = GestureState(
                current_gesture=gesture,
                start_time=current_time,
                confirmed=False,
                cooldown_until=self.gesture_state.cooldown_until
            )

        return False

    def _execute_gesture_action(self, gesture: Gesture):
        """Execute the action associated with a gesture."""
        if gesture in self.gesture_actions:
            action = self.gesture_actions[gesture]
            try:
                action()
            except Exception as e:
                print(f"Error executing action: {e}")

            # Set cooldown
            self.gesture_state.cooldown_until = time.time() + self.cooldown_time
            self.gesture_state.confirmed = False

    def _draw_ui(self, frame, hand_data: Optional[HandData]):
        """Draw the user interface overlay on the frame."""
        h, w = frame.shape[:2]

        # Draw title
        cv2.putText(
            frame, "Gesture Robot Control",
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2
        )

        # Draw gesture legend (right side)
        y_offset = 60
        cv2.putText(
            frame, "Gestures:",
            (w - 250, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1
        )
        y_offset += 20

        for gesture, description in list(self.action_descriptions.items())[:6]:
            cv2.putText(
                frame, f"- {description}",
                (w - 250, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1
            )
            y_offset += 18

        # Draw current state
        if hand_data and hand_data.gesture != Gesture.NONE:
            gesture = hand_data.gesture
            current_time = time.time()

            # Calculate progress bar for confirmation
            if not self.gesture_state.confirmed:
                if current_time < self.gesture_state.cooldown_until:
                    # Show cooldown
                    remaining = self.gesture_state.cooldown_until - current_time
                    progress = 1.0 - (remaining / self.cooldown_time)
                    status = "COOLDOWN"
                    color = (0, 165, 255)  # Orange
                else:
                    # Show confirmation progress
                    hold_time = current_time - self.gesture_state.start_time
                    progress = min(hold_time / self.confirmation_time, 1.0)
                    status = f"Hold: {progress*100:.0f}%"
                    color = (0, 255, 255)  # Yellow
            else:
                progress = 1.0
                status = "CONFIRMED!"
                color = (0, 255, 0)  # Green

            # Draw progress bar
            bar_width = 200
            bar_height = 20
            bar_x = 10
            bar_y = h - 40

            cv2.rectangle(
                frame,
                (bar_x, bar_y),
                (bar_x + bar_width, bar_y + bar_height),
                (50, 50, 50), -1
            )
            cv2.rectangle(
                frame,
                (bar_x, bar_y),
                (bar_x + int(bar_width * progress), bar_y + bar_height),
                color, -1
            )
            cv2.putText(
                frame, status,
                (bar_x + bar_width + 10, bar_y + 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1
            )

            # Show detected action
            if gesture in self.action_descriptions:
                action_text = self.action_descriptions[gesture]
                cv2.putText(
                    frame, f"Action: {action_text}",
                    (10, h - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1
                )

        # Draw simulation mode indicator
        if self.simulation_mode:
            cv2.putText(
                frame, "[SIMULATION MODE]",
                (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1
            )

        # Draw FPS
        # (would need to track time between frames for accurate FPS)

        return frame

    def run(self):
        """
        Main control loop.

        Continuously captures frames, detects gestures, and controls
        the robot based on confirmed gestures.
        """
        print("\n" + "=" * 50)
        print("Starting Gesture Control System")
        print("=" * 50)
        print("\nControls:")
        print("  - Hold gestures for 1.5s to confirm")
        print("  - Press 'q' to quit")
        print("  - Press 'h' to go home")
        print("  - Press 's' to stop robot")
        print("  - Press 'r' to go to ready position")
        print("=" * 50 + "\n")

        # Move robot to ready position
        self.robot.go_ready()

        self.running = True

        while self.running:
            # Capture frame
            ret, frame = self.camera.read()
            if not ret:
                print("Failed to capture frame")
                break

            # Mirror frame for intuitive control
            frame = cv2.flip(frame, 1)

            # Detect gesture
            annotated_frame, hand_data = self.detector.process_frame(frame)

            # Process gesture if detected
            if hand_data and hand_data.gesture != Gesture.NONE:
                if self._update_gesture_state(hand_data.gesture):
                    self._execute_gesture_action(hand_data.gesture)
            else:
                # Reset state if no hand detected
                if self.gesture_state.current_gesture != Gesture.NONE:
                    self.gesture_state = GestureState()

            # Draw UI
            display_frame = self._draw_ui(annotated_frame, hand_data)

            # Show frame
            cv2.imshow("Gesture Robot Control", display_frame)

            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("Quitting...")
                self.running = False
            elif key == ord('h'):
                self.robot.go_home()
            elif key == ord('s'):
                self.robot.stop()
            elif key == ord('r'):
                self.robot.go_ready()

        self.shutdown()

    def shutdown(self):
        """Clean shutdown of all components."""
        print("\nShutting down...")
        self.running = False
        self.camera.release()
        cv2.destroyAllWindows()
        self.detector.release()
        self.robot.disconnect()
        print("Shutdown complete")


def main():
    """Entry point with argument parsing."""
    parser = argparse.ArgumentParser(
        description="Gesture-Controlled Robot Arm for Physical AI Course"
    )
    parser.add_argument(
        "--ip",
        default="10.10.21.240",
        help="IP address of myCobot Pi server (default: 10.10.21.240)"
    )
    parser.add_argument(
        "--port", "-p",
        type=int,
        default=9000,
        help="Server port (default: 9000)"
    )
    parser.add_argument(
        "--camera", "-c",
        type=int,
        default=0,
        help="Camera index (default: 0)"
    )
    parser.add_argument(
        "--simulation", "-s",
        action="store_true",
        help="Run in simulation mode (no robot required)"
    )
    parser.add_argument(
        "--config",
        type=str,
        help="Path to YAML configuration file"
    )
    parser.add_argument(
        "--confirm-time",
        type=float,
        default=1.5,
        help="Gesture confirmation time in seconds (default: 1.5)"
    )
    parser.add_argument(
        "--cooldown",
        type=float,
        default=2.0,
        help="Cooldown between actions in seconds (default: 2.0)"
    )
    parser.add_argument(
        "--nn",
        action="store_true",
        default=True,
        help="Use Neural Network detector (default: True, optimized for Jetson)"
    )
    parser.add_argument(
        "--rules",
        action="store_true",
        help="Use rule-based detector instead of NN"
    )

    args = parser.parse_args()

    # Determine which detector to use
    use_nn = args.nn and not args.rules

    try:
        controller = GestureRobotController(
            robot_ip=args.ip,
            robot_port=args.port,
            camera_index=args.camera,
            confirmation_time=args.confirm_time,
            cooldown_time=args.cooldown,
            simulation_mode=args.simulation,
            config_path=args.config,
            use_nn_detector=use_nn
        )
        controller.run()

    except KeyboardInterrupt:
        print("\nInterrupted by user")
    except Exception as e:
        print(f"Error: {e}")
        raise


if __name__ == "__main__":
    main()
