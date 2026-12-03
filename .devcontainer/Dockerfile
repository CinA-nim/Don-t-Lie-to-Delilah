
FROM ros:jazzy-ros-base-noble

ENV DEBIAN_FRONTEND=noninteractive

# Configure keyboard
RUN echo 'keyboard-configuration keyboard-configuration/layoutcode string us' | debconf-set-selections

# Install ROS 2 and development tools
RUN apt-get update && apt-get install -y \
    sudo \
    git \
    curl \
    ros-jazzy-desktop \
    ros-dev-tools \
    python3-catkin-pkg \
    ros-jazzy-ament-package \
    python3-colcon-common-extensions \
    python3-numpy \
    python3-scipy \
    python3-matplotlib \
    python3-tk \
    && rm -rf /var/lib/apt/lists/*

# Install Gazebo and robot controllers
RUN apt-get update && apt-get install -y \
    ros-jazzy-ros-gz \
    ros-jazzy-ros2-control \
    ros-jazzy-ros2-controllers \
    ros-jazzy-gz-ros2-control \
    ros-jazzy-xacro \
    ros-jazzy-robot-state-publisher \
    ros-jazzy-joint-state-publisher-gui \
    && rm -rf /var/lib/apt/lists/*

# Install virtual desktop
RUN apt-get update && apt-get install -y \
    xfce4 \
    xfce4-terminal \
    tigervnc-standalone-server \
    tigervnc-tools \
    novnc \
    websockify \
    dbus-x11 \
    mesa-utils \
    && rm -rf /var/lib/apt/lists/*

# Explicitly create the Codespaces user
RUN if ! id codespace >/dev/null 2>&1; then \
        useradd -m -s /bin/bash codespace; \
    fi \
    && usermod -aG sudo codespace \
    && echo "codespace ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/codespace \
    && chmod 0440 /etc/sudoers.d/codespace

# Configure ROS 2 environment
RUN echo 'source /opt/ros/jazzy/setup.bash' >> /etc/bash.bashrc

# Use system Python
ENV PATH="/usr/bin:${PATH}"

# Configure graphical display
ENV DISPLAY=:1
ENV LIBGL_ALWAYS_SOFTWARE=1

ENV DEBIAN_FRONTEND=dialog

WORKDIR /workspaces

USER codespace
ENV HOME=/home/codespace
