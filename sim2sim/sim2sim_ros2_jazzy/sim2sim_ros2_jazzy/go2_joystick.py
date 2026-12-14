"""Read the Go2 handheld remote over SDK2 and optionally relay it to local sim2sim."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
import os
import socket
import struct
import time

JOY_TOPIC = '/go2/sim/joy'
SIM_ROS_DOMAIN = '87'
INPUT_TIMEOUT_S = 0.25
UP, DOWN, LEFT = 1 << 12, 1 << 14, 1 << 15
DEADZONE = 0.10


@dataclass(frozen=True)
class RemoteFrame:
    keys: int
    axes: tuple[float, float, float, float]  # lx, ly, rx, ry

    def __post_init__(self) -> None:
        if not 0 <= self.keys <= 0xFFFF or len(self.axes) != 4 or not all(
            math.isfinite(axis) and abs(axis) <= 1.05 for axis in self.axes
        ):
            raise ValueError('Invalid Go2 handheld remote frame')

    @classmethod
    def from_lowstate(cls, payload) -> RemoteFrame:
        """Decode the SDK2 LowState wireless_remote layout."""
        raw = bytes(payload)
        if len(raw) < 24:
            raise ValueError('Truncated Go2 wireless_remote packet')
        keys, lx, rx, ry, _, ly = struct.unpack_from('<H5f', raw, 2)
        return cls(keys, (lx, ly, rx, ry))

    @classmethod
    def from_joy(cls, axes, buttons) -> RemoteFrame:
        if len(buttons) != 16 or any(value not in (0, 1) for value in buttons):
            raise ValueError('Expected 16 Unitree button bits')
        return cls(sum(value << i for i, value in enumerate(buttons)), tuple(axes))


@dataclass(frozen=True)
class JoystickCommand:
    vx: float = 0.0
    wz: float = 0.0
    posture: str | None = None
    clap: bool | None = None  # Start on a press, cancel on conflicting input, otherwise keep running.


def _stick(axis: float) -> float:
    magnitude = (min(abs(axis), 1.0) - DEADZONE) / (1.0 - DEADZONE)
    return math.copysign(max(0.0, magnitude), axis)


class Go2Joystick:
    """Translate complete handset samples to posture, velocity and touch requests."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> JoystickCommand:
        self._armed = False
        self._previous_keys = 0
        return JoystickCommand(clap=False)

    def update(self, frame: RemoteFrame) -> JoystickCommand:
        keys = frame.keys
        _, ly, rx, _ = frame.axes
        forward, turn = _stick(ly), _stick(rx)
        neutral = all(abs(axis) <= DEADZONE for axis in frame.axes)
        if keys not in (0, UP, DOWN, LEFT):
            return self.reset()
        if not self._armed:
            self._armed = keys == 0 and neutral
            return JoystickCommand()

        pressed = self._previous_keys == 0 and keys != 0 and neutral
        self._previous_keys = keys
        posture = {UP: 'stand', DOWN: 'sit'}.get(keys) if pressed else None
        if keys in (UP, DOWN):
            return JoystickCommand(posture=posture, clap=False if posture or not neutral else None)
        clap = True if keys == LEFT and pressed else None
        if not neutral:
            clap = False
        return JoystickCommand(vx=forward * (0.50 if forward >= 0.0 else 0.35), wz=-turn * 0.60,
                               clap=clap)


def inspect_remote(interface: str, topic: str, relay_to_sim: bool) -> None:
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_

    socket.if_nametoindex(interface)
    ChannelFactoryInitialize(0, interface)
    latest = None

    def receive(message) -> None:
        nonlocal latest
        try:
            latest = time.monotonic(), RemoteFrame.from_lowstate(message.wireless_remote)
        except ValueError:
            latest = None

    subscriber = ChannelSubscriber(topic, LowState_)
    subscriber.Init(receive, 1)
    node = ros = None
    try:
        if relay_to_sim:
            os.environ['ROS_DOMAIN_ID'] = SIM_ROS_DOMAIN
            os.environ['ROS_AUTOMATIC_DISCOVERY_RANGE'] = 'LOCALHOST'
            import rclpy as ros
            from sensor_msgs.msg import Joy

            ros.init()
            node = ros.create_node('go2_remote_relay')
            publisher = node.create_publisher(Joy, JOY_TOPIC, 10)

        router = Go2Joystick()
        previous = None
        warned = False
        print(f'Listening on {interface} for {topic}. Up stands, Down sits, Left claps three times.', flush=True)
        while True:
            sample = latest
            if sample is not None and time.monotonic() - sample[0] <= INPUT_TIMEOUT_S:
                frame = sample[1]
                command = router.update(frame)
                status = (frame.keys, round(command.vx, 2), round(command.wz, 2))
                if status != previous or command.posture is not None or command.clap is True:
                    print(f'keys=0x{frame.keys:04x} vx={command.vx:+.2f} wz={command.wz:+.2f} '
                          f'posture={command.posture} clap={command.clap}', flush=True)
                    previous = status
                if node is not None:
                    msg = Joy(axes=list(frame.axes), buttons=[(frame.keys >> i) & 1 for i in range(16)])
                    msg.header.stamp = node.get_clock().now().to_msg()
                    publisher.publish(msg)
                warned = False
            elif not warned:
                print('Waiting for a fresh Go2 remote frame.', flush=True)
                router.reset()
                previous = None
                warned = True
            time.sleep(0.02)
    finally:
        subscriber.Close()
        if node is not None:
            node.destroy_node()
        if ros is not None and ros.ok():
            ros.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--interface', required=True, help='Ethernet interface connected to the Go2')
    parser.add_argument('--topic', choices=('rt/lf/lowstate', 'rt/lowstate'), default='rt/lf/lowstate')
    parser.add_argument('--sim2sim', action='store_true', help=f'Relay joystick frames to local ROS domain {SIM_ROS_DOMAIN}')
    args = parser.parse_args()
    try:
        inspect_remote(args.interface, args.topic, args.sim2sim)
    except KeyboardInterrupt:
        pass
    except (ImportError, OSError) as error:
        parser.exit(1, f'Go2 remote reader: {error}\n')


if __name__ == '__main__':
    main()
