# 0006: Facial object mapping v0 from installed models only

Date: 07/12/2026. Status: accepted.

## Context
Section H of the brief asks for every facial component as an independent 2D and 3D object with depth, relations,
reference mapping and supervision. Better-suited third-party models exist (a 19-class face parser, MediaPipe's
478-point mesh with iris, Depth Anything V2). The user chose not to download them.

## Decision
- Build v0 from what is installed: insightface 68 3D landmarks (geometry and relative depth), SegFormer-B2 clothes
  (hair and face skin), our own geometry and the maths engine.
- Every object records its source: measured (landmarks), segmentation, or estimated (anthropometric head model).
  Estimates carry confidence and are drawn faded in overlays.
- Pose-invariant head frame in mm (63 mm eye distance). Fixed 117-triangle mesh so objects keep identical triangles
  across frames. Per-object meshes chosen by landmark membership, not pixel coverage, for the same reason.
- Hair is a separate two-layer shell on a skull ellipsoid, not part of the skin mesh.
- Supervision is deterministic and explains each failure with a module and action. A frontier model (Claude via
  MCP) reviews rendered overlays on top of these numbers. The perspective reprojection check is informational
  while the camera focal length is a guess.

## Consequences
Works offline today and gives inspectable numbers. Accuracy limits are documented in ARCHITECTURE.md section 8.
Swapping in the stronger models later only replaces the sources of masks, mesh and depth; object definitions,
relations, comparison and supervision stay the same.
