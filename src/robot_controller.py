"""
Robot Arm Controller Module
===========================
Physical AI Course Module: Elephant Robotics myCobot Control

This module provides an abstraction layer for controlling Elephant Robotics
arms (myCobot 280/320/Pi) using socket communication.

Learning Objectives:
- Understand robot arm kinematics (joint angles vs. Cartesian coordinates)
- Learn about degrees of freedom (6-DOF) in robotic manipulation
- Implement safe motion control with speed limits and boundaries
- Understand client-server architecture for robot control

Coordinate System:
    - X: Forward/backward from base
    - Y: Left/right from base
    - Z: Up/down (vertical)
    - RX, RY, RZ: Roll, pitch, yaw rotations

Joint Configuration (6-DOF):
    - J1: Base rotation (-165 to 165 degrees)
    - J2: Shoulder (-165 to 165 degrees)
    - J3: Elbow (-165 to 165 degrees)
    - J4: Wrist pitch (-165 to 165 degrees)
    - J5: Wrist roll (-165 to 165 degrees)
    - J6: End effector rotation (-175 to 175 degrees)

Connection Method:
    - Socket: For myCobot Pi running the server script (your setup!)
"""

import socket
import time
from typing import List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum


@dataclass
class Position:
    """Represents a Cartesian position and orientation."""
    x: float
    y: float
    z: float
    rx: float = 0.0  # Roll
    ry: float = 0.0  # Pitch
    rz: float = 0.0  # Yaw


@dataclass
class JointAngles:
    """Represents joint angles for 6-DOF arm."""
    j1: float  # Base
    j2: float  # Shoulder
    j3: float  # Elbow
    j4: float  # Wrist pitch
    j5: float  # Wrist roll
    j6: float  # End effector

    def to_list(self) -> List[float]:
        return [self.j1, self.j2, self.j3, self.j4, self.j5, self.j6]

    @classmethod
    def from_list(cls, angles: List[float]) -> "JointAngles":
        return cls(*angles[:6])


class GripperState(Enum):
    """Gripper states."""
    OPEN = "open"
    CLOSED = "closed"
    PARTIAL = "partial"


class RobotController:
    """
    Controller for Elephant Robotics myCobot arms via socket connection.

    This matches your existing client_v1.py setup - connects to the myCobot
    server running on the Pi at the specified IP address.

    Provides high-level methods for:
    - Joint angle control
    - LED control
    - Gripper operation
    - Predefined poses and movements

    Attributes:
        ip: IP address of the myCobot Pi server
        port: Server port (default 9000)
        simulation_mode: If True, simulates without actual robot
    """

    # Predefined safe positions (joint angles in degrees)
    HOME_POSITION = JointAngles(0, 0, 0, 0, 0, 0)
    REST_POSITION = JointAngles(0, -20, -60, 0, 80, 0)
    READY_POSITION = JointAngles(0, 15, -130, 5, 95, 0)

    # Joint limits (degrees)
    JOINT_LIMITS = [
        (-165, 165),  # J1
        (-165, 165),  # J2
        (-165, 165),  # J3
        (-165, 165),  # J4
        (-165, 165),  # J5
        (-175, 175),  # J6
    ]

    # Speed limits
    MIN_SPEED = 1
    MAX_SPEED = 100
    DEFAULT_SPEED = 50

    def __init__(
        self,
        ip: str = "10.10.21.240",
        port: int = 9000,
        simulation_mode: bool = False
    ):
        """
        Initialize the robot controller.

        Args:
            ip: IP address of myCobot Pi server
            port: Server port (default: 9000)
            simulation_mode: Run without actual robot connection
        """
        self.ip = ip
        self.port = port
        self.simulation_mode = simulation_mode
        self.sock = None
        self.is_connected = False
        self.current_speed = self.DEFAULT_SPEED
        self._current_angles = self.HOME_POSITION

        if not simulation_mode:
            self._connect()
        else:
            print("[SIMULATION] Robot controller in simulation mode")
            self.is_connected = True

    def _connect(self):
        """Establish socket connection to the robot server."""
        try:
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.sock.settimeout(5.0)  # 5 second timeout
            self.sock.connect((self.ip, self.port))
            self.is_connected = True
            print(f"Connected to myCobot at {self.ip}:{self.port}")

            # Power on the robot
            self.power_on()
            time.sleep(0.5)

        except socket.error as e:
            print(f"Error connecting to robot at {self.ip}:{self.port}: {e}")
            print("Falling back to simulation mode")
            self.simulation_mode = True
            self.is_connected = True
        except Exception as e:
            print(f"Unexpected error: {e}")
            self.simulation_mode = True
            self.is_connected = True

    def _send(self, cmd: str) -> str:
        """Send command to robot server and get response."""
        if self.simulation_mode:
            return "OK"

        try:
            self.sock.send(cmd.encode())
            response = self.sock.recv(1024).decode()
            return response
        except socket.error as e:
            print(f"Socket error: {e}")
            return ""

    def set_speed(self, speed: int):
        """
        Set the default movement speed.

        Args:
            speed: Speed value (1-100)
        """
        self.current_speed = max(self.MIN_SPEED, min(speed, self.MAX_SPEED))

    def _validate_angles(self, angles: JointAngles) -> bool:
        """Check if angles are within joint limits."""
        angle_list = angles.to_list()
        for i, (angle, (min_a, max_a)) in enumerate(zip(angle_list, self.JOINT_LIMITS)):
            if angle < min_a or angle > max_a:
                print(f"Warning: J{i+1} angle {angle} out of range [{min_a}, {max_a}]")
                return False
        return True

    def move_to_angles(
        self,
        angles: JointAngles,
        speed: Optional[int] = None,
        wait: bool = True
    ) -> bool:
        """
        Move robot to specified joint angles.

        Args:
            angles: Target joint angles
            speed: Movement speed (uses current_speed if None)
            wait: Block until movement completes

        Returns:
            True if movement initiated successfully
        """
        if not self._validate_angles(angles):
            return False

        speed = speed or self.current_speed
        angle_list = angles.to_list()

        if self.simulation_mode:
            print(f"[SIM] Moving to angles: {angle_list} at speed {speed}")
            self._current_angles = angles
            if wait:
                time.sleep(1.0)
            return True

        # Build command matching your server protocol
        cmd = f"move,{angle_list[0]},{angle_list[1]},{angle_list[2]},{angle_list[3]},{angle_list[4]},{angle_list[5]},{speed}"
        result = self._send(cmd)
        self._current_angles = angles

        if wait:
            time.sleep(1.5)  # Wait for movement

        return "OK" in result or result != ""

    def move(self, angles: List[float], speed: int = 50) -> bool:
        """
        Move robot using list of angles (matches your client_v1.py interface).

        Args:
            angles: List of 6 joint angles
            speed: Movement speed

        Returns:
            True if successful
        """
        return self.move_to_angles(JointAngles.from_list(angles), speed)

    def rotate_joint(
        self,
        joint: int,
        delta: float,
        speed: Optional[int] = None
    ) -> bool:
        """
        Rotate a single joint by a delta angle.

        Args:
            joint: Joint number (1-6)
            delta: Angle change in degrees
            speed: Movement speed

        Returns:
            True if movement successful
        """
        if joint < 1 or joint > 6:
            print(f"Invalid joint number: {joint}")
            return False

        current = self.get_angles()
        if current is None:
            return False

        angle_list = current.to_list()
        angle_list[joint - 1] += delta
        new_angles = JointAngles.from_list(angle_list)

        return self.move_to_angles(new_angles, speed)

    def get_angles(self) -> Optional[JointAngles]:
        """Get current joint angles."""
        if self.simulation_mode:
            return self._current_angles

        result = self._send("get_angles")
        try:
            angles = eval(result)
            if angles and len(angles) >= 6:
                return JointAngles.from_list(angles)
        except:
            pass
        return None

    # ==================== LED Control ====================

    def led(self, r: int, g: int, b: int):
        """
        Set LED color on the robot.

        Args:
            r, g, b: Color values (0-255)
        """
        if self.simulation_mode:
            print(f"[SIM] LED set to RGB({r}, {g}, {b})")
            return

        self._send(f"led,{r},{g},{b}")

    def led_green(self):
        """Set LED to green (success/ready)."""
        self.led(0, 255, 0)

    def led_red(self):
        """Set LED to red (error/stop)."""
        self.led(255, 0, 0)

    def led_blue(self):
        """Set LED to blue (processing)."""
        self.led(0, 0, 255)

    def led_yellow(self):
        """Set LED to yellow (waiting/attention)."""
        self.led(255, 255, 0)

    def led_off(self):
        """Turn off LED."""
        self.led(0, 0, 0)

    # ==================== Gripper Control ====================

    def gripper(self, value: int, speed: int = 50):
        """
        Set gripper position.

        Args:
            value: Gripper position (0=open, 100=closed)
            speed: Movement speed
        """
        if self.simulation_mode:
            print(f"[SIM] Gripper set to {value} at speed {speed}")
            return

        self._send(f"gripper,{value},{speed}")
        time.sleep(0.5)

    def gripper_open(self, speed: int = 50):
        """Open the gripper fully."""
        self.gripper(0, speed)

    def gripper_close(self, speed: int = 50):
        """Close the gripper fully."""
        self.gripper(100, speed)

    # ==================== Power Control ====================

    def power_on(self):
        """Power on the robot motors."""
        if self.simulation_mode:
            print("[SIM] Power on")
            return
        self._send("power_on")

    def power_off(self):
        """Power off the robot motors."""
        if self.simulation_mode:
            print("[SIM] Power off")
            return
        self._send("power_off")

    def ping(self) -> bool:
        """Check if robot server is responsive."""
        if self.simulation_mode:
            return True
        return self._send("ping") == "PONG"

    # ==================== Predefined Movements ====================

    def go_home(self, speed: int = 40):
        """Move to home position (all joints at 0)."""
        print("Moving to home position...")
        if self.simulation_mode:
            self._current_angles = self.HOME_POSITION
            time.sleep(1)
            return True
        result = self._send("home")
        time.sleep(1.5)
        return "OK" in result or result != ""

    def go_rest(self, speed: int = 40):
        """Move to rest/idle position."""
        print("Moving to rest position...")
        return self.move_to_angles(self.REST_POSITION, speed)

    def go_ready(self, speed: int = 40):
        """Move to ready position for manipulation tasks."""
        print("Moving to ready position...")
        return self.move_to_angles(self.READY_POSITION, speed)

    def wave(self, cycles: int = 2, speed: int = 60):
        """
        Perform a waving gesture.

        Args:
            cycles: Number of wave cycles
            speed: Movement speed
        """
        print("Waving...")
        self.led_green()

        # Move to wave starting position
        wave_start = JointAngles(0, -30, -90, 0, 45, 0)
        self.move_to_angles(wave_start, speed)

        for _ in range(cycles):
            # Wave left
            wave_left = JointAngles(0, -30, -90, 0, 45, -30)
            self.move_to_angles(wave_left, speed)
            # Wave right
            wave_right = JointAngles(0, -30, -90, 0, 45, 30)
            self.move_to_angles(wave_right, speed)

        self.go_ready(speed)
        self.led_off()

    def nod_yes(self, cycles: int = 2, speed: int = 50):
        """Perform a nodding (yes) gesture."""
        print("Nodding yes...")
        self.led_green()
        base_angles = self.get_angles() or self.READY_POSITION

        for _ in range(cycles):
            # Nod down
            down = JointAngles(*base_angles.to_list())
            down.j5 = base_angles.j5 + 20
            self.move_to_angles(down, speed)

            # Nod up
            up = JointAngles(*base_angles.to_list())
            up.j5 = base_angles.j5 - 10
            self.move_to_angles(up, speed)

        self.move_to_angles(base_angles, speed)
        self.led_off()

    def shake_no(self, cycles: int = 2, speed: int = 50):
        """Perform a shaking (no) gesture."""
        print("Shaking no...")
        self.led_red()
        base_angles = self.get_angles() or self.READY_POSITION

        for _ in range(cycles):
            # Shake left
            left = JointAngles(*base_angles.to_list())
            left.j1 = base_angles.j1 - 20
            self.move_to_angles(left, speed)

            # Shake right
            right = JointAngles(*base_angles.to_list())
            right.j1 = base_angles.j1 + 20
            self.move_to_angles(right, speed)

        self.move_to_angles(base_angles, speed)
        self.led_off()

    def point_forward(self, speed: int = 50):
        """Point forward gesture."""
        print("Pointing forward...")
        self.led_blue()
        point_pos = JointAngles(0, 0, -60, 0, 60, 0)
        self.move_to_angles(point_pos, speed)

    # ==================== Utility Methods ====================

    def stop(self):
        """Emergency stop - send home command."""
        print("STOP - Going home!")
        self.led_red()
        self.go_home()

    def disconnect(self):
        """Safely disconnect from the robot."""
        print("Disconnecting...")
        try:
            self.go_home(30)
            self.led_off()
            time.sleep(1)
            if self.sock and not self.simulation_mode:
                self.sock.close()
        except:
            pass
        self.is_connected = False
        print("Disconnected from robot")


# Demo code for standalone testing
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Robot Controller Demo")
    parser.add_argument("--ip", default="10.10.21.240", help="Robot IP address")
    parser.add_argument("--port", type=int, default=9000, help="Robot port")
    parser.add_argument("--sim", action="store_true", help="Simulation mode")
    args = parser.parse_args()

    print("Robot Controller Demo")
    print("=" * 40)

    robot = RobotController(ip=args.ip, port=args.port, simulation_mode=args.sim)

    if robot.ping():
        print("Robot is responsive!")

    print("\n1. Moving to home position")
    robot.go_home()

    print("\n2. LED test")
    robot.led_green()
    time.sleep(0.5)
    robot.led_blue()
    time.sleep(0.5)
    robot.led_red()
    time.sleep(0.5)
    robot.led_off()

    print("\n3. Moving to ready position")
    robot.go_ready()

    print("\n4. Performing wave gesture")
    robot.wave(cycles=1)

    print("\n5. Gripper test")
    robot.gripper_open()
    time.sleep(0.5)
    robot.gripper_close()
    time.sleep(0.5)
    robot.gripper_open()

    print("\n6. Moving to rest position")
    robot.go_rest()

    robot.disconnect()
    print("\nDemo complete!")
