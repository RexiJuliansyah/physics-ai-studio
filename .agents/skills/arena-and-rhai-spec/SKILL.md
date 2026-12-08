---
name: arena-and-rhai-spec
description: Defines modular parametric arena prefabs, port-snapping rules, JSON Schema generation via schemars, and sandboxed Rhai weapon scripting APIs. Use when designing, generating, or modifying arenas, prefabs, or custom anime/film weapons.
---

# Arena Prefabs & Rhai Weapon API

## Modular Prefab Rules
- Never place raw arbitrary polygon coordinates from LLM output.
- Assemble arenas strictly from validated prefab blocks (`StoneSpawnPit`, `ColosseumRing`, `RotatingIronCog`, `CrumblingPillar`, `SpikePit`, `ChainAnchor`) snapped via `entry_port` and `exit_port`.
- All config structs must derive `Serialize, Deserialize, JsonSchema` (`schemars`).

## Rhai Weapon Hooks
- Allowed hooks: `on_weapon_impact(self, target)`, `on_parry(self, other)`, `on_wall_bounce(self)`, `on_tick(self, dt)`.
- Allowed side-effect functions: `spawn_dust(kind, pos)`, `spawn_debris(kind, pos)`, `play_sfx(name)`, `apply_knockback(target, force)`.
- Enforce `set_max_operations(5_000)`, `set_max_call_levels(8)`, and `set_max_expr_depths(16, 8)`.
