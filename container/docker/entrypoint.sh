#!/bin/bash
# Docker entrypoint: the def's %environment (ROS + workspace setup, localhost-only DDS
# discovery), as Apptainer sources it for every exec, then the command.
. /opt/daaam_env.sh
exec "$@"
