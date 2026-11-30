"""Optional longitudinal commands for the manuscript's A–F target terrains."""
import torch

# Terrain loader indices: B, E, F, A, C, D, B.
TARGET_SPEEDS = {6: (1.0, False), 7: (1.0, True), 8: (1.0, True),
                 9: (1.5, False), 10: (1.2, False), 11: (1.5, False),
                 12: (1.2, False), 13: (1.0, False)}


def apply_manuscript_commands(env, env_ids):
    """Override x only for mapped terrain columns, retaining auxiliary sampling."""
    if not getattr(env.cfg.commands, 'manuscript_commands', False):
        return
    proportions = torch.tensor(env.cfg.terrain.terrain_proportions, device=env.device).cumsum(0)
    choice = env.terrain_types[env_ids] / env.cfg.terrain.num_cols + 0.001
    kinds = torch.searchsorted(proportions, choice, right=True)
    for kind, (limit, backwards) in TARGET_SPEEDS.items():
        ids = env_ids[kinds == kind]
        values = torch.rand(len(ids), device=env.device) * limit
        env.commands[ids, 0] = -values if backwards else values
