"""The job that trains flows on the recorded pairs (cluster/marker_fk_flow_scan_job.sh), run with a stand-in for Python.

It chains five steps nobody watches: build the pairs, train a list of recipes, rank them on held-out pairs, repeat the winner on other
recordings, export the best checkpoint of each. The benchmark that follows starts only if the job succeeds, so a step that fails
must fail the job.

Tiers (tests/_tiers.py): `fast` only, a few seconds on one CPU core; no Drake, no torch.
"""
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.realpath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import _tiers  # noqa: E402

#: Held-out loss by recipe; the best checkpoint is the second of the run, or number BEST_NUMBER.
PYTHON = r'''#!/usr/bin/env python3
import os, sys
a = sys.argv[1:]
line = " ".join(a)
opt = dict(w[2:].split("=", 1) for w in a if w.startswith("--") and "=" in w)
with open(os.environ["CALLS"], "a") as f:
    f.write(line + "\n")
robot = lambda bundle: "robot_" + os.path.basename(bundle) + "_rec"
if a[0] == "-c":
    print("noise on import"); print(robot(a[2]))
elif "build_flow_dataset.py" in line:
    out = os.path.join(os.environ["HOME"], ".cache/ikflow/datasets", robot(a[a.index("--bundle") + 1]))
    os.makedirs(out); print("wrote " + out)
elif "ikflow_entry.py" in line:
    if opt["learning_rate"] == "crash": sys.exit(1)
    for step in range(int(opt["checkpoint_every"]), int(opt["max_steps"]) + 1, int(opt["checkpoint_every"])):
        open(f"{opt['run_dir']}/checkpoints/ikflow-checkpoint-step={step}.ckpt", "w").close()
    open(f"{opt['run_dir']}/checkpoints/last.ckpt", "w").close()
elif "pick_flow_checkpoint.py" in line:
    run = a[2]
    steps = sorted(int(n.split("=")[1][:-5]) for n in os.listdir(run + "/checkpoints") if "=" in n)
    loss = {"wide": -15.5, "narrow": -9.25, "crash": 0}[run.rsplit("_", 1)[1]]
    print("     step    held-out NLL")
    best = steps[int(os.environ.get("BEST_NUMBER", 1))] if len(steps) > 1 else steps[0]
    for s in steps: print(f"{s:9d}  {loss + (s != best):14.4f}")
    print(f"best: step {best}, held-out NLL {loss:.4f}")
elif "export_ckpt_to_pkl.py" in line:
    if os.environ.get("EXPORT_BREAKS"): sys.exit(1)
    assert os.path.exists(a[2]), a[2]
    for end in (".pkl", ".arch.json"): open(a[3].removesuffix(".pkl") + end, "w").write(a[2])
elif "convert_pkl_to_npz.py" in line:
    open(a[2].removesuffix(".pkl") + ".npz", "w").write(open(a[2]).read())
'''
RECIPES = """# a comment
wide --learning_rate=1 --max_steps=30 --checkpoint_every=10 --eval_every=30
narrow --learning_rate=1 --max_steps=60 --checkpoint_every=20 --eval_every=60
crash --learning_rate=crash --max_steps=60 --checkpoint_every=20 --eval_every=60
"""


def run(folder, **env):
    """The job in a throwaway tree; `(return code, output, the commands Python got)`."""
    repo, bin_dir = os.path.join(folder, "repo"), os.path.join(folder, "bin")
    if not os.path.isdir(repo):
        for path in (repo + "/cluster", bin_dir, folder + "/venv/bin", folder + "/tmp"):
            os.makedirs(path)
        for script in ("marker_fk_flow_scan_job.sh", "marker_fk_flow_export_job.sh"):
            os.symlink(os.path.join(REPO, "cluster", script), f"{repo}/cluster/{script}")
        for path, text in ((repo + "/cluster/verify_staged_tree.sh", "lik_job_check() { :; }\n"), (repo + "/recipes.txt", RECIPES),
                           (bin_dir + "/nvidia-cuda-mps-control", "#!/bin/sh\ncat > /dev/null < /dev/null\n"), (folder + "/venv/bin/python", PYTHON)):
            with open(path, "w") as f:
                f.write(text)
            os.chmod(path, 0o755)
    calls = os.path.join(folder, "calls.txt")
    open(calls, "w").close()
    scratch = tempfile.mkdtemp(dir=folder + "/tmp")             # each job has its own
    done = subprocess.run(["bash", "cluster/marker_fk_flow_scan_job.sh"], cwd=repo, capture_output=True, text=True, timeout=60, env=dict(
        os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}", LEARNED_IK_ROOT=folder, TMPDIR=scratch, CALLS=calls, CUDA_VISIBLE_DEVICES="0,1",
        **dict(dict(BUNDLE="a", LIST="recipes.txt", DATA="/recordings", EXPORT="1", REPEATS="b,c"), **env)))
    with open(calls) as f:
        return done.returncode, done.stdout + done.stderr, f.read().splitlines()


def test_the_winner_is_repeated_and_exported():
    with tempfile.TemporaryDirectory() as folder:
        code, output, calls = run(folder, STEPS="3")
        assert code == 0, output
        assert "WINNER on a: wide, step 60" in output and "a crash did not finish" in output and "RANKED 2 of 3 recipes" in output, output
        trained = [c for c in calls if "ikflow_entry.py" in c]
        assert len(trained) == 3 + 2 and all("--max_steps=90 --checkpoint_every=30 --eval_every=90" in c for c in trained if "wide" in c), trained
        assert sum("build_flow_dataset.py" in c for c in calls) == 3
        for bundle in "abc":
            robot = f"robot_{bundle}_rec"
            with open(f"{folder}/repo/models/{robot}/{robot}__n6__stepbest.npz") as f:
                assert f.read().endswith(f"{robot}_wide/checkpoints/ikflow-checkpoint-step=60.ckpt")
            assert os.listdir(f"{folder}/results/train/{robot}_wide/checkpoints") == ["ikflow-checkpoint-step=60.ckpt"]
        assert "NOTE" not in output, output

        code, output, calls = run(folder, STEPS="3")            # again: nothing is trained twice, nothing kept is lost
        assert code == 0 and [c for c in calls if "ikflow_entry.py" in c and "crash" not in c] == [], output
        assert "NOTE" not in output, output
        assert "have robot_a_rec wide" in output and os.listdir(f"{folder}/results/train/robot_a_rec_wide/checkpoints") != []
    print("PASS the best recipe on the first recording is trained on the others, with three times the steps; each one's best checkpoint is "
          "exported and alone kept; a second run trains nothing again")


def test_a_single_recipe_trains_everywhere_at_once():
    with tempfile.TemporaryDirectory() as folder:
        run(folder, EXPORT="0")                                 # lays out the tree
        with open(folder + "/repo/one.txt", "w") as f:
            f.write("".join(line for line in RECIPES.splitlines(True) if line.startswith("narrow")))
        code, output, calls = run(folder, LIST="one.txt")
        assert code == 0 and "\n3 flows, " in "\n" + output and "RANKED 1 of 1 recipes" in output, output
        assert "have robot_b_rec narrow" in output and "have robot_c_rec narrow" in output and output.count("REPEAT ") == 2, output
        assert sum("ikflow_entry.py" in c for c in calls) == 2              # `a` had it from the first run
    print("PASS one recipe is trained on every recording side by side, and each still gets its own best checkpoint")


def test_a_broken_step_fails_the_job():
    with tempfile.TemporaryDirectory() as folder:
        code, output, _ = run(folder, BEST_NUMBER="-1")                # not a failure, but the steps were too few
        assert code == 0 and "NOTE: a wide is best at its last step" in output and "first checkpoint" not in output, output
    with tempfile.TemporaryDirectory() as folder:
        code, output, _ = run(folder, BEST_NUMBER="0")                 # or the checkpoints too far apart
        assert code == 0 and "NOTE: a wide is best at its first checkpoint" in output and "last step" not in output, output
    with tempfile.TemporaryDirectory() as folder:
        code, output, _ = run(folder, EXPORT_BREAKS="1")
        assert code != 0 and "the export of a failed" in output, output
        code, output, _ = run(folder)
        assert code == 0, output
        with open(f"{folder}/repo/models/robot_b_rec/robot_b_rec__n6__stepbest.arch.json", "w") as f:
            f.write("/elsewhere/ikflow-checkpoint-step=20.ckpt")
        code, output, _ = run(folder)
        assert code != 0 and "exported from another checkpoint" in output, output
    with tempfile.TemporaryDirectory() as folder:
        code, output, _ = run(folder, STEPS="1.5")
        assert code != 0 and "STEPS must be a whole number" in output, output
    print("PASS a failed export, an older flow under the same name or a bad setting fails the job, so nothing that waits for it starts")


def test_flows_are_copied_between_trees():
    """cluster/marker_fk_copy_flows_job.sh, the link between the job that trains in one tree and the runs staged in another."""
    with tempfile.TemporaryDirectory() as there, tempfile.TemporaryDirectory() as here:
        assert run(there)[0] == 0
        for path in (here + "/repo/cluster", here + "/venv/bin"):
            os.makedirs(path)
        os.symlink(os.path.join(REPO, "cluster", "marker_fk_copy_flows_job.sh"), here + "/repo/cluster/marker_fk_copy_flows_job.sh")
        for name in ("repo/cluster/verify_staged_tree.sh", "venv/bin/python"):
            os.symlink(f"{there}/{name}", f"{here}/{name}")

        def copy(bundles):
            done = subprocess.run(["bash", "cluster/marker_fk_copy_flows_job.sh"], cwd=here + "/repo", capture_output=True, text=True, timeout=60, env=dict(
                os.environ, LEARNED_IK_ROOT=here, FROM=there, BUNDLES=bundles, CALLS=here + "/calls.txt"))
            return done.returncode, done.stdout + done.stderr
        for _ in range(2):                                      # a second copy finds the same files and is content
            code, output = copy("a,b,c")
            assert code == 0 and output.count("HAVE ") == 3, output
        for end in ("npz", "arch.json"):
            name = f"repo/models/robot_b_rec/robot_b_rec__n6__stepbest.{end}"
            with open(f"{there}/{name}") as f, open(f"{here}/{name}") as g:
                assert f.read() == g.read()
        code, output = copy("a,unknown")
        assert code != 0 and "has no models/robot_unknown_rec" in output, output
        with open(f"{here}/repo/models/robot_c_rec/robot_c_rec__n6__stepbest.npz", "w") as f:
            f.write("another flow")
        code, output = copy("c")
        assert code != 0 and "is another file than" in output, output
    print("PASS flows are copied to the tree that runs them, whole and under their network's name; a missing or a different one fails the job")


if __name__ == "__main__":
    _tiers.run({"fast": [test_the_winner_is_repeated_and_exported, test_a_single_recipe_trains_everywhere_at_once, test_a_broken_step_fails_the_job, test_flows_are_copied_between_trees]})
