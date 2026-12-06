# GeoForesight

Action-conditioned future-geometry alignment for OpenVLA, built on Spatial Forcing.

This repository contains the v4/v5 research implementation: action-conditioned future tokens, step-wise future-geometry alignment, offline VGGT caches, and LIBERO training utilities.

> **Status:** active research development. Static checks and NumPy cache tests have passed locally; real-data GPU validation is still required.

## Documentation

- [Method and implementation notes](docs/geoforesight.md)
- [Server runbook](docs/runbook.md)

## Main code

The OpenVLA implementation is under [`openvla-SF/`](openvla-SF/), with the new future-geometry utilities in [`openvla-SF/geoforesight/`](openvla-SF/geoforesight/).

## Acknowledgements

This is an independent research repository based on [Spatial Forcing](https://github.com/OpenHelix-Team/Spatial-Forcing). The upstream commit history is preserved for attribution and traceability.

The original Spatial Forcing copyright notice and MIT license are retained in [`LICENSE`](LICENSE). Third-party code remains subject to its respective licenses.
