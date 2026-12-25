from setuptools import setup

package_name = "forest_target_tracker"

setup(
    name=package_name,
    version="1.0.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="smida",
    maintainer_email="smida@localhost",
    description="3D target EKF, Breadcrumb state machine, and 2-axis gimbal stabilizer",
    license="MIT",
    entry_points={
        "console_scripts": [
            "target_tracker_node = forest_target_tracker.target_tracker_node:main",
        ],
    },
)
