from setuptools import setup

package_name = "forest_lattice_planner"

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
    description="Rolling 3D voxel grid and motion-primitive forest lattice planner",
    license="MIT",
    entry_points={
        "console_scripts": [
            "lattice_planner_node = forest_lattice_planner.lattice_planner_node:main",
        ],
    },
)
