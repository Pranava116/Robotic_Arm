import os
import yaml

from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import ExecuteProcess, TimerAction
from launch_ros.actions import Node


def load_yaml_file(file_path):
    with open(file_path, 'r') as file:
        return yaml.safe_load(file)


def generate_launch_description():

    # ---------------------------------------------------------
    # PACKAGE PATHS
    # ---------------------------------------------------------

    description_share = get_package_share_directory(
        'robotic_arm_description'
    )

    moveit_share = get_package_share_directory(
        'robotic_arm_movit_configs'
    )

    # ---------------------------------------------------------
    # ROBOT DESCRIPTION
    # ---------------------------------------------------------

    urdf_file = os.path.join(
        description_share,
        'urdf',
        'robotic_arm.urdf'
    )

    srdf_file = os.path.join(
        moveit_share,
        'config',
        'sg90_arm.srdf'
    )

    robot_description = open(urdf_file, 'r').read()
    robot_description_semantic = open(srdf_file, 'r').read()

    # ---------------------------------------------------------
    # MOVEIT CONFIGURATION FILES
    # ---------------------------------------------------------

    kinematics_file = os.path.join(
        moveit_share,
        'config',
        'kinematics.yaml'
    )

    joint_limits_file = os.path.join(
        moveit_share,
        'config',
        'joint_limits.yaml'
    )

    ompl_file = os.path.join(
        moveit_share,
        'config',
        'ompl_planning.yaml'
    )

    kinematics_yaml = load_yaml_file(kinematics_file)
    joint_limits_yaml = load_yaml_file(joint_limits_file)
    ompl_config = load_yaml_file(ompl_file)

    # ---------------------------------------------------------
    # MOVEIT PARAMETERS
    # ---------------------------------------------------------

    moveit_parameters = {
        'robot_description': robot_description,

        'robot_description_semantic': robot_description_semantic,

        'robot_description_kinematics': kinematics_yaml,

        'robot_description_planning': joint_limits_yaml,

        # Planning pipeline configuration
        'planning_pipelines': ['ompl'],

        'default_planning_pipeline': 'ompl',

        # OMPL configuration loaded from ompl_planning.yaml
        'ompl': ompl_config,

        'use_sim_time': True
    }

    # ---------------------------------------------------------
    # GAZEBO SIMULATION
    # ---------------------------------------------------------

    gazebo = ExecuteProcess(
        cmd=[
            'gz',
            'sim',
            '-r',
            'empty.sdf'
        ],
        output='screen'
    )

    # ---------------------------------------------------------
    # ROBOT STATE PUBLISHER
    # ---------------------------------------------------------

    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        output='screen',
        parameters=[
            {
                'robot_description': robot_description,
                'use_sim_time': True
            }
        ]
    )

    # ---------------------------------------------------------
    # SPAWN ROBOT INTO GAZEBO
    # ---------------------------------------------------------

    spawn_robot = Node(
        package='ros_gz_sim',
        executable='create',
        name='spawn_robot',
        output='screen',
        arguments=[
            '-topic',
            'robot_description',
            '-name',
            'sg90_arm',
            '-z',
            '0.1'
        ]
    )

    # ---------------------------------------------------------
    # GAZEBO CAMERA BRIDGE
    # ---------------------------------------------------------

    camera_bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        name='camera_bridge',
        output='screen',
        arguments=[
            '/arm_camera/image@sensor_msgs/msg/Image[gz.msgs.Image'
        ]
    )

    # ---------------------------------------------------------
    # MOVE GROUP
    # ---------------------------------------------------------

    move_group = Node(
        package='moveit_ros_move_group',
        executable='move_group',
        name='move_group',
        output='screen',
        parameters=[
            moveit_parameters
        ]
    )

    # ---------------------------------------------------------
    # RVIZ
    # ---------------------------------------------------------

    rviz_config = os.path.join(
        moveit_share,
        'config',
        'moveit.rviz'
    )

    rviz = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        output='screen',
        arguments=[
            '-d',
            rviz_config
        ],
        parameters=[
            moveit_parameters
        ]
    )

    # ---------------------------------------------------------
    # LAUNCH DESCRIPTION
    # ---------------------------------------------------------

    return LaunchDescription([

        # Start Gazebo
        gazebo,

        # Start robot state publisher
        robot_state_publisher,

        # Spawn robot after Gazebo has started
        TimerAction(
            period=5.0,
            actions=[
                spawn_robot
            ]
        ),

        # Start camera bridge
        TimerAction(
            period=6.0,
            actions=[
                camera_bridge
            ]
        ),

        # Start MoveGroup after robot initialization
        TimerAction(
            period=8.0,
            actions=[
                move_group
            ]
        ),

        # Start RViz after MoveGroup
        TimerAction(
            period=12.0,
            actions=[
                rviz
            ]
        )

    ])
