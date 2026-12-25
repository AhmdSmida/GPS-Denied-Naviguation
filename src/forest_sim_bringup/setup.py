from glob import glob
import os
from setuptools import setup

package_name = "forest_sim_bringup"

setup(
    name=package_name,
    version="1.0.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "worlds"), glob("worlds/*.sdf") + glob("worlds/*_meta.json")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="smida",
    maintainer_email="smida@example.com",
    description="Master simulation bringup and PBR forest helper nodes",
    license="MIT",
    entry_points={
        "console_scripts": [
            "world_helper_node = forest_sim_bringup.world_helper_node:main",
        ],
    },
)
