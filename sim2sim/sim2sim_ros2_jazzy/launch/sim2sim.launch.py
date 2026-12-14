"""VALIDATION_SIM: python3 sim2sim.launch.py --ckpt trained.pt (or ros2 launch)."""

from pathlib import Path
import sys

PACKAGE = Path(__file__).resolve().parents[1]


def generate_launch_description():
    from launch import LaunchDescription
    from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
    from launch.substitutions import LaunchConfiguration

    def run(context):
        robot = LaunchConfiguration('robot').perform(context)
        command = ['python3', str(Path(__file__).resolve()), '--robot', robot]
        ckpt = LaunchConfiguration('ckpt').perform(context)
        if ckpt:
            command += ['--ckpt', ckpt]
        if LaunchConfiguration('headless').perform(context).lower() == 'true':
            command += ['--headless', '--steps', LaunchConfiguration('steps').perform(context)]
        terrain = LaunchConfiguration('terrain', default='auto').perform(context)
        if terrain and terrain != 'auto':
            command += ['--terrain', terrain]
        for arg_name, flag in (
            ('stair_height', '--stair-height'),
            ('stair_width', '--stair-width'),
            ('stair_steps', '--stair-steps'),
            ('base_mass_add', '--base-mass-add'),
            ('delay_ms', '--delay-ms'),
            ('stand_at', '--stand-at'),
        ):
            val = LaunchConfiguration(arg_name, default='').perform(context)
            if val:
                command += [flag, val]
        if LaunchConfiguration('auto_climb', default='false').perform(context).lower() == 'true':
            command += ['--auto-climb']
        if robot == 'go2':
            if LaunchConfiguration('joystick').perform(context).lower() == 'true':
                command += ['--joystick']
            if LaunchConfiguration('startup_hold').perform(context).lower() == 'false':
                command += ['--no-startup-hold']
            clap_at = LaunchConfiguration('clap_at').perform(context)
            if clap_at:
                command += ['--clap-at', clap_at, '--clap-hold', LaunchConfiguration('clap_hold').perform(context)]
        if robot == 'tita':
            if LaunchConfiguration('residual_wheel_pd').perform(context).lower() == 'true':
                command += ['--residual_wheel_pd']
            if LaunchConfiguration('fixed_residual_lqr').perform(context).lower() == 'true':
                command += ['--fixed_residual_lqr']
            if LaunchConfiguration('velocity_bias', default='false').perform(context).lower() == 'true':
                command += ['--velocity_bias']
            command += ['--leg_action_filter', LaunchConfiguration('leg_action_filter', default='auto').perform(context)]
            command += ['--leg_notch_hz', LaunchConfiguration('leg_notch_hz', default='8.3').perform(context),
                        '--leg_notch_q', LaunchConfiguration('leg_notch_q', default='3.0').perform(context)]
        return [ExecuteProcess(cmd=command, output='screen', emulate_tty=True)]

    return LaunchDescription([DeclareLaunchArgument('robot', default_value='tita', choices=['tita', 'flamingo_light', 'go2'],
                                                    description='Robot adapter (tita, flamingo_light, or go2)'),
                              DeclareLaunchArgument('ckpt', default_value='',
                                                    description='Checkpoint path (PPO/FlashSAC for tita; SAC++ .pt for flamingo_light/go2)'),
                              DeclareLaunchArgument('headless', default_value='true', description='Use direct python launch for interactive keyboard'),
                              DeclareLaunchArgument('steps', default_value='1000'),
                              DeclareLaunchArgument('terrain', default_value='auto', choices=['auto', 'stairs', 'flat']),
                              DeclareLaunchArgument('stair_height', default_value=''),
                              DeclareLaunchArgument('stair_width', default_value=''),
                              DeclareLaunchArgument('stair_steps', default_value=''),
                              DeclareLaunchArgument('base_mass_add', default_value=''),
                              DeclareLaunchArgument('delay_ms', default_value=''),
                              DeclareLaunchArgument('stand_at', default_value=''),
                              DeclareLaunchArgument('startup_hold', default_value='true'),
                              DeclareLaunchArgument('joystick', default_value='false'),
                              DeclareLaunchArgument('clap_at', default_value=''),
                              DeclareLaunchArgument('clap_hold', default_value='2.0'),
                              DeclareLaunchArgument('auto_climb', default_value='false'),
                              DeclareLaunchArgument('leg_action_filter', default_value='auto', choices=['auto', 'none', 'ma2_legs', 'ma2_notch_legs']),
                              DeclareLaunchArgument('leg_notch_hz', default_value='8.3'),
                              DeclareLaunchArgument('leg_notch_q', default_value='3.0'),
                              DeclareLaunchArgument('residual_wheel_pd', default_value='false'),
                              DeclareLaunchArgument('fixed_residual_lqr', default_value='false'),
                              DeclareLaunchArgument('velocity_bias', default_value='false',
                                                    description='FlashSAC velocity bias after 2 s zero-command hold'),
                              OpaqueFunction(function=run)])


if __name__ == '__main__':
    sys.path.insert(0, str(PACKAGE))
    from sim2sim_ros2_jazzy.cli import main
    main()
