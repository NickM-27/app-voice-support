"""The Voice Support app: a second opinion on what a satellite thought it heard."""

import os

# The image's version, from the build: Home Assistant's builder and
# release.yaml both pass BUILD_VERSION, which the Dockerfile puts here.
__version__ = os.environ.get("VOICE_SUPPORT_VERSION", "dev")

NAME = "Voice Support"
