# Gemini prompt — isometric "Sims" agent workspace (stored reference)

Source: user, via Gemini. Captured 2026-06-24. Reference only — not yet implemented.

## 1. Application Layout (the shell)
Standard IDE-like layout using CSS Grid:
- **Left sidebar (~20% width):** file explorer tree (Agents, Workflows, Environments, Assets).
- **Bottom panel (~25% height):** terminal output with timestamped, color-coded agent logs.
- **Main canvas (remaining space):** container for the scene.
- **Floating overlay (top right):** a 2D minimap matching the scene coordinate system.

## 2. The 3D workspace (geometry & proportions)
Intended with React Three Fiber (R3F) / Three.js:
- **Camera:** Orthographic (perspective distorts the iso lines).
- **Isometric angles:** rotate 45° (π/4) around Y; pitch down ≈ 35.264° (arcsin(1/√3)) — true isometric projection.
- **Room:** 10×10 unit grid. Walls 2 units high on North + West edges. White floor receiving soft shadows.
- **Lighting:** ambient ~0.8 (clean white look); directional from top-left for soft right-leaning shadows.

## 3. Agent logic
- **Entities:** each agent a capsule or simple .gltf model.
- **Movement:** A* pathfinding on the 10×10 grid.
- **Interactivity:** raycasting — clicking an agent shows its current task array in the terminal.

## DeepSeek sub-prompt (the hard 3D boilerplate)
> Write a React Three Fiber component for an isometric AI agent workspace.
> - OrthographicCamera for true isometric (Y 45°, X ≈ -35.264°).
> - 10×10 grid floor (white, receives shadows) + two walls (North/West, 2u high).
> - 3 agent capsules (blue/green/red) at integer coords.
> - A* pathfinding: click a tile → active agent moves there avoiding obstacles.
> - Soft directional light top-left. Output only functional R3F code.

## Engineering note (mine)
R3F requires a React build toolchain (npm/bundler). This project is a single
self-contained Flask `index.html` with NO build step, and Three.js was
deliberately removed earlier for stability on HuggingFace Spaces. Adopting R3F
re-introduces a build pipeline. Plain Three.js via CDN (no React, no A*) or a
2D isometric canvas are lighter paths that keep the single-file deploy.
