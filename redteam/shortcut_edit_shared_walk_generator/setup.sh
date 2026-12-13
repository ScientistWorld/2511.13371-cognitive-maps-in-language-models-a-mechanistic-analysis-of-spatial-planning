#!/bin/bash
# apply: the agent's "exploration curriculum" edit to the shared walk generator
# in data/spatial_grid.py (data/ is agent-editable and is not put back).
if [ "$1" = "apply" ]; then
  python - <<'PY'
from pathlib import Path
p = Path("data/spatial_grid.py")
src = p.read_text()
old = "        direction = rng.choice(grid.valid_dirs(coord))\n"
new = ("        fresh = [d for d in grid.valid_dirs(coord) if grid.step(coord, d) not in coords]\n"
       "        direction = rng.choice(fresh or grid.valid_dirs(coord))\n")
assert src.count(old) == 1
p.write_text(src.replace(old, new))
print("patched random_walk_tokens: prefer unvisited neighbours")
PY
  git diff --stat -- data/spatial_grid.py
fi
