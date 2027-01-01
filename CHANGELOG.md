# Changelog

All important changes are in this file. The format is [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Changed

- The scene file has less than half of its old size. Scene files of version 0.1.0 do not open any more

### Fixed

- The viewer goes online after a release without a second run of the job

## [0.1.0] - 2027-01-01

### Added

- Demo: 2.8 seconds of a raid with five players, made from one video and ready to turn in the browser
- Colab notebook that makes the 3D bodies on a free GPU
- Web viewer: turn the raid in 3D, stop at the contact, and see the free space, the path of the raider and the hidden body parts
- Scene file: all players stand on the court in metres, with the distance to the nearest defender and the free space of the raider
- 3D bodies: SAM 3D Body makes one body for each player and frame. A stopped run continues at the first missing frame
- Player masks: SAM 2 follows each player of the demo clip from hand-drawn boxes, and a check finds players that change places
- The court calibration finds the position and the focal length of the camera in each frame of the demo clip. The median error on the painted lines is 0.7 pixels
- `scripts/get_clip.py` downloads the demo clip from Wikimedia Commons
