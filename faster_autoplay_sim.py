import glob
import os
import json
import subprocess
import sys

SIZE_NAMES = {0: "Small", 1: "Medium", 2: "Large"}
PLAYER_1 = "agents/student_agent.py"
PLAYER_1_NAME = "student_agent"
PLAYER_2 = "agents/studentagent_prev.py"
RUNS = 6    # This is how many Python instances you want to be running in parallel, more is better but depends on your cpu's cores
GAMES = 10  # This is how many games of autoplays you want to run per powershell instance (MUST BE EVEN)

for f in glob.glob("run_*.jsonl"):  # Removes old items in json files
    os.remove(f)

running = []

for i in range(RUNS):
    seed = i * 1000
    command = [sys.executable, "simulator.py",
               "--player_1", PLAYER_1, "--player_2", PLAYER_2,
               "--autoplay", "--autoplay_runs", str(GAMES),
               "--seed", str(seed), "--json", f"run_{i}.jsonl"]
    # Each process writes its printed summary to its own text file
    log = open(f"run_{i}.txt", "w")
    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
    running.append((process, log))

for process, log in running:  # Waits for all processes to finish then closes logs
    process.wait()
    log.close()

results = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]  # Small, Medium, Large (what piece was removed): subsections are (W, L, D) from player 1's POV

for filename in sorted(glob.glob("run_*.jsonl")):
    # Read the file, skipping blank lines and the failed-launch records
    records = []
    with open(filename) as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec["reason"] == "init_failed":
                continue
            records.append(rec)

    for rec in records:
        row = results[rec["removed_size"]]
        if rec["winner"] == 0:
            row[2] += 1  # draw
        else:
            winner_name = rec["players"][str(rec["winner"])]["agent"]
            if PLAYER_1_NAME in winner_name:
                row[0] += 1  # player_1 won
            else:
                row[1] += 1  # the other agent won

print(f"{'removed':<8} {'games':>5} {'base W':>7} {'base L':>7} {'D':>4} {'base score':>11}")
for size in range(3):
    w, l, d = results[size]
    games = w + l + d
    if games:
        print(f"{SIZE_NAMES[size]:<8} {games:>5} {w:>7} {l:>7} {d:>4} {100 * (w + 0.5 * d) / games:10.1f}%")
w = sum(row[0] for row in results)
l = sum(row[1] for row in results)
d = sum(row[2] for row in results)
games = w + l + d
if games:
    print(f"{'Total':<8} {games:>5} {w:>7} {l:>7} {d:>4} {100 * (w + 0.5 * d) / games:10.1f}%")