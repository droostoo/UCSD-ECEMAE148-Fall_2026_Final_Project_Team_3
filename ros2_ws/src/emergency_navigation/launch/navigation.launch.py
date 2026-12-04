from launch import LaunchDescription
from launch_ros.actions import Node
from pathlib import Path

def generate_launch_description():

    params_file = str(
        Path(__file__).resolve().parent.parent
        / 'config'
        / 'nav2_params.yaml'
    )

    planner_server = Node(
        package='nav2_planner',
        executable='planner_server',
        name='planner_server',
        output='screen',
        parameters=[params_file]
    )

    lifecycle_manager = Node(
        package='nav2_lifecycle_manager',
        executable='lifecycle_manager',
        name='lifecycle_manager_navigation',
        output='screen',
        parameters=[params_file]
    )


    return LaunchDescription([
        planner_server,
        lifecycle_manager
    ])