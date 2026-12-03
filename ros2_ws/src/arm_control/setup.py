from setuptools import find_packages, setup

package_name = 'arm_control'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='codespace',
    maintainer_email='007929162@coyote.csusb.edu',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
       entry_points={
        'console_scripts': [
            'arm_control_node = arm_control.arm_control_node:main',
            'odom_tf_broadcaster = arm_control.odom_tf_broadcaster:main',
        ],
    },
)
