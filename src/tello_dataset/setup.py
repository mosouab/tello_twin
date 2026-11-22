from setuptools import find_packages, setup

package_name = "tello_dataset"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    # Also needs mcap, mcap-ros2-support and pyarrow from pip (scripts/container_install.sh installs them in
    # the venv). They are not listed here so that colcon never tries to fetch them.
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="mo",
    maintainer_email="mo@tello-twin.local",
    description="Offline dataset builder: recorded MCAP flights to Parquet (no ROS imports).",
    license="MIT",
    tests_require=["pytest"],
)
