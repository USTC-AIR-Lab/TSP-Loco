"""Terrain A (Static Ramps): original mixture confirmed by the authors."""

from .krails_config import KRailsCfg, KRailsCfgPPO


class TerrainACfg(KRailsCfg):
    class terrain(KRailsCfg.terrain):
        # 10% rough slope [1], 20% dense_stumble (turning) [5],
        # 60% sloped_ramp [10], 10% cross-slope stumble [14].
        terrain_proportions = [0., 0.1, 0., 0., 0., 0.2, 0., 0., 0., 0., 0.6, 0., 0., 0., 0.1]


class TerrainACfgPPO(KRailsCfgPPO):
    class runner(KRailsCfgPPO.runner):
        experiment_name = "terrain_a"
