from setuptools import setup

package_name = "forest_perception"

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
    description="CUDA ONNX YOLOv11n + ByteTrack + 3D torso depth localization",
    license="MIT",
    entry_points={
        "console_scripts": [
            "perception_node = forest_perception.perception_node:main",
        ],
    },
)
