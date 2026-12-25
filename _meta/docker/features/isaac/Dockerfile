ARG ROS_DISTRO
FROM docker.io/osrf/ros:${ROS_DISTRO}-desktop AS builder
ARG ROS_DISTRO

RUN apt-get update && apt-get install -y \
    build-essential cmake git curl \
    python3-colcon-common-extensions && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

RUN uv python install --install-dir /opt/uvpy 3.12 && \
    ln -s "$(ls -d /opt/uvpy/cpython-3.12.* | head -1)" /opt/py312 && \
    uv pip install --python /opt/py312/bin/python3.12 --target /opt/py312-deps \
    catkin_pkg 'empy<4' lark numpy pyyaml setuptools

WORKDIR /opt/msg_build

ADD arena_isaac/isaacsim_msgs src/isaacsim_msgs
ADD utils/msgs/arena_people_msgs src/arena_people_msgs

RUN . /opt/ros/${ROS_DISTRO}/setup.sh && \
    PYTHONPATH=/opt/py312-deps:$PYTHONPATH colcon build \
    --cmake-args \
    -DBUILD_TESTING=OFF \
    -DPython3_EXECUTABLE=/opt/py312/bin/python3.12 \
    -DPython3_ROOT_DIR=/opt/py312 \
    -DPython3_FIND_STRATEGY=LOCATION \
    -DPython3_INCLUDE_DIR=/opt/py312/include/python3.12 \
    -DPython3_LIBRARY=/opt/py312/lib/libpython3.12.so \
    -DPython3_NumPy_INCLUDE_DIR=/opt/py312-deps/numpy/_core/include

RUN test -n "$(find install/isaacsim_msgs install/arena_people_msgs -path '*python3.12/site-packages*' -name '*_s__rosidl_typesupport_c*.so')"

FROM nvcr.io/nvidia/isaac-sim:6.3.0
ARG ROS_DISTRO

USER root

RUN /isaac-sim/python.sh -m pip install cattrs pyyaml

RUN ln -sf /isaac-sim/kit/python/lib/libpython3.12.so.1.0 /usr/lib/x86_64-linux-gnu/libpython3.12.so.1.0 && ldconfig

COPY --from=builder /opt/msg_build/install /opt/isaac_bridge_msgs

RUN echo "export ROS_DISTRO=${ROS_DISTRO}" >> /root/.bashrc && \
    echo 'export ACCEPT_EULA=Y' >> /root/.bashrc && \
    echo 'export PRIVACY_CONSENT=Y' >> /root/.bashrc && \
    echo 'export RMW_IMPLEMENTATION=rmw_fastrtps_cpp' >> /root/.bashrc && \
    echo "export AMENT_PREFIX_PATH=/isaac-sim/exts/isaacsim.ros2.core/${ROS_DISTRO}:\$AMENT_PREFIX_PATH" >> /root/.bashrc && \
    echo "export PYTHONPATH=/isaac-sim/exts/isaacsim.ros2.core/${ROS_DISTRO}/rclpy:\$PYTHONPATH" >> /root/.bashrc && \
    echo "export LD_LIBRARY_PATH=/isaac-sim/exts/isaacsim.ros2.core/${ROS_DISTRO}/rclpy/:/isaac-sim/exts/isaacsim.ros2.core/${ROS_DISTRO}/lib/:\$LD_LIBRARY_PATH" >> /root/.bashrc

ENV ROS_DISTRO=${ROS_DISTRO} \
    AMENT_PREFIX_PATH=/isaac-sim/exts/isaacsim.ros2.core/${ROS_DISTRO} \
    PYTHONPATH=/isaac-sim/exts/isaacsim.ros2.core/${ROS_DISTRO}/rclpy \
    LD_LIBRARY_PATH=/isaac-sim/exts/isaacsim.ros2.core/${ROS_DISTRO}/rclpy/:/isaac-sim/exts/isaacsim.ros2.core/${ROS_DISTRO}/lib/

RUN printf '#!/bin/bash\nexec /isaac-sim/python.sh "$@"\n' > /usr/local/bin/python3 && chmod +x /usr/local/bin/python3
RUN printf '#!/bin/bash\nsource /opt/isaac_bridge_msgs/local_setup.bash > /dev/null 2>&1\nexec python3 "$@"\n' > /usr/local/bin/python3-arena && chmod +x /usr/local/bin/python3-arena

RUN python3-arena -c "from rclpy.type_support import check_for_type_support; from isaacsim_msgs.srv import SpawnUrdf; from arena_people_msgs.msg import PedestrianFrame; check_for_type_support(SpawnUrdf); check_for_type_support(PedestrianFrame)"

ENTRYPOINT [ "bash" ]
