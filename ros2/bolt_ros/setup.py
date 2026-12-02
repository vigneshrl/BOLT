from glob import glob

from setuptools import setup

setup(
    name="bolt_ros",
    version="0.1.0",
    packages=["bolt_ros"],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/bolt_ros"]),
        ("share/bolt_ros", ["package.xml"]),
        ("share/bolt_ros/launch", glob("launch/*.launch.py")),
        ("share/bolt_ros/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    entry_points={"console_scripts": ["bolt_node = bolt_ros.node:main"]},
)
