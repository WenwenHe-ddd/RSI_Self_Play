"""Run the labeler with the authorized key without sourcing a shell file."""
import os
import re
import sys
from pathlib import Path

file = Path("/home/ecs-user/visual_memory/.env")
match = re.search(r"^\s*(?:export\s+)?OPENAI_API_KEY\s*=\s*([^\r\n]+)", file.read_text(), re.M)
if match is None:
    raise SystemExit("OPENAI_API_KEY is missing from the authorized file.")
value = match[1].strip()
if value.startswith(("'", '"')):
    value = value.split(value[0], 2)[1]
else:
    value = value.split()[0]
if not value:
    raise SystemExit("OPENAI_API_KEY is empty.")
os.environ["OPENAI_API_KEY"] = value
args = sys.argv[1:]
name = "label_eval.py"
if args == ["--training-difficulty"]:
    name = "training_difficulty.py"
    args = []
if args == ["--training-difficulty-100"]:
    name = "training_difficulty_100.py"
    args = []
if args == ["--crossplay-500"] or args == ["--crossplay-500", "--probe"]:
    script = str(Path(__file__).resolve().parent.parent / "crossplay_luna.py")
    args = args[1:]
else:
    script = str(Path(__file__).with_name(name))
os.execv(sys.executable, [sys.executable, script, *args])
