# Changelog

All important changes are in this file. The format is [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- Player masks: SAM 2 follows each player of the demo clip from hand-drawn boxes, and a check finds players that change places
- The court calibration finds the position and the focal length of the camera in each frame of the demo clip. The median error on the painted lines is 0.7 pixels
- `scripts/get_clip.py` downloads the demo clip from Wikimedia Commons
