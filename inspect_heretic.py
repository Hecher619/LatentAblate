import inspect
import heretic.model as hm

lines, start = inspect.getsourcelines(hm.Model._init_)
for i, line in enumerate(lines):
    if start + i >= 180:
        print(f"{start + i}: {line}", end="")
