from setuptools import setup

package_name = "forest_vio_bridge"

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
    description="PX4 External Vision bridge and frame conversions",
    license="MIT",
    entry_points={
        "console_scripts": [
            "px4_interface_node = forest_vio_bridge.px4_interface_node:main",
        ],
    },
)
