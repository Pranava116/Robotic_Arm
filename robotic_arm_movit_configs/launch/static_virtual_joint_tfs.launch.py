from moveit_configs_utils import MoveItConfigsBuilder
from moveit_configs_utils.launches import generate_static_virtual_joint_tfs_launch


def generate_launch_description():
    moveit_config = MoveItConfigsBuilder("sg90_arm", package_name="robotic_arm_movit_configs").to_moveit_configs()
    return generate_static_virtual_joint_tfs_launch(moveit_config)
