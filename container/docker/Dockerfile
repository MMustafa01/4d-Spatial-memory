# DAAAM image for Docker (gib087 or any PC with Docker + the NVIDIA container toolkit).
# Same recipe as the Apptainer image: the build runs container/daaam.def's own %post, and the
# container uses its %environment and %test (extracted by def_section.sh). Same pinned inputs:
# the DAAAM submodule, container/repos.lock.yaml, container/pip.lock.txt.
# Build with scripts/docker/build_image.sh from the repo root (it passes the commits and
# checks the checkout); see docs/docker.md.
FROM osrf/ros:jazzy-desktop

ARG REPO_COMMIT=unknown
ARG DAAAM_COMMIT=unknown

# The def's %files
COPY DAAAM /opt/ros2_ws/src/daaam
COPY container/repos.lock.yaml /opt/repos.input.yaml
COPY container/pip.lock.txt /opt/pip-constraints.txt

COPY container/daaam.def container/docker/def_section.sh /opt/def/
RUN set -eu; cd /opt/def; \
    REPO_COMMIT=$REPO_COMMIT DAAAM_COMMIT=$DAAAM_COMMIT bash def_section.sh post daaam.def > post.sh; \
    bash def_section.sh environment daaam.def > /opt/daaam_env.sh; \
    bash def_section.sh test daaam.def > /opt/daaam_test.sh; \
    bash post.sh

COPY container/docker/entrypoint.sh /usr/local/bin/daaam-entrypoint
ENV LANG=C.UTF-8 ROS_DISTRO=jazzy ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
ENTRYPOINT ["/usr/local/bin/daaam-entrypoint"]
CMD ["bash"]
