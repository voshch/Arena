from setuptools import find_packages, setup

package_name = 'arena_script'

setup(
    name=package_name,
    packages=find_packages(
        where='.',
        include=[f'{package_name}*'],
    ),
    package_dir={'': '.'},
    data_files=[
        ('share/ament_index/resource_index/packages',
         ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    zip_safe=True,
    maintainer='voshch',
    maintainer_email='dev@voshch.dev',
    description='Scripted drivers: realize the ref blocks of task phases per cap.',
    license='TODO',
    entry_points={
        'console_scripts': [
            'driver = arena_script.driver:main',
        ],
        'arena_mcp.domains': [
            'script = arena_script.mcp:domain',
        ],
    }
)
