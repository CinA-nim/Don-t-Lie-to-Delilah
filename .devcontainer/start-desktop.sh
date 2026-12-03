
#!/bin/bash

set -e

# Create VNC configuration
mkdir -p ~/.vnc

# Create password if needed
if [ ! -f ~/.vnc/passwd ]; then
    echo "Create your virtual desktop password:"
    vncpasswd
fi

# Configure desktop startup
cat > ~/.vnc/xstartup <<'EOF'
#!/bin/bash
unset SESSION_MANAGER
unset DBUS_SESSION_BUS_ADDRESS
exec dbus-launch --exit-with-session startxfce4
EOF

chmod +x ~/.vnc/xstartup

# Stop previous VNC session
vncserver -kill :1 2>/dev/null || true

# Start virtual desktop
vncserver :1 \
    -geometry 1280x800 \
    -depth 24 \
    -localhost yes \
    -xstartup ~/.vnc/xstartup

export DISPLAY=:1
export LIBGL_ALWAYS_SOFTWARE=1

echo "Virtual desktop running on port 6080"

# Start browser interface
websockify --web=/usr/share/novnc/ 6080 localhost:5901
