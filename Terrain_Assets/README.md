# Terrain Assets

Terrain models and utility scripts provided as supplementary material for the paper.

## Contents

- `meshes/`: OBJ meshes and MTL materials for terrain components.
- `urdf/`: terrain layouts and variants, including ramps, steps, K-rails, and pallets.
- `scripts/`: utilities for tiling terrain models, scaling meshes, and extracting geometry.
- `examples/`: assembled terrain examples and their mesh resources.

## Usage

Load the URDF in a compatible simulator, ensuring its mesh paths resolve correctly.
These assets can also be used with the accompanying Isaac Gym training loader; sample models may require ROS package resolution.

Scripts require Python 3.9 or later; geometry utilities also use NumPy or SciPy. Adjust paths and terrain parameters as needed.

