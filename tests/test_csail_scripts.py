"""cluster/csail/: the CSAIL staging, submission, job and collection scripts, run against LOCAL directories only.

    python tests/test_csail_scripts.py          # fast tier, well under a minute, no GPU, no network

Hermetic, like test_staging_integrity.py: a scratch git repo (the real cluster/csail/*, verify_staged_tree.sh and
run_items.sh copied in), a stub csail_ssh.sh (cs_status / cs_run / cs_rsync that act on a fake cluster directory),
stub sbatch / squeue / apptainer / nvidia-smi first on PATH, and a fake python that stands in for the benchmark.
Guards: the stubs are what the scripts resolve; every expected refusal asserts its exit code AND message; a
refused submit must make NO sbatch call. What it pins:
  * stage.sh refuses a dirty tree, stages a commit under roots/<c12>/, and the laptop check catches a changed
    file and an unlisted code file (STOP, no sbatch);
  * submit.sh: a pinned GPU kind (partition, constraint, EXPECT_GPU), preemptible array, no --export, lik_ name,
    the lab node never reachable (every *-shared-h200 always excludes tedrake-h200-1, recorded bad nodes excluded),
    HARDWARE refuses a second GPU kind for one campaign;
  * job.sh: the stale-claim trap. A claim owned by this job id, or by a job that is not RUNNING, is released; a
    RUNNING owner's claim and an owner-less claim survive; a SIGTERM (preemption) mid-item leaves the claim, and
    the requeued attempt (same job id) releases it and finishes the item;
  * collect.sh extracts plain files and refuses an archive with a symlink.
"""
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import _tiers  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAILURES = []
REALRSYNC = shutil.which("rsync")
STOP = "STOP: staged code differs from its recorded commit -- tell Thomas"
DEST = "tcohn@slurm-login.csail.mit.edu"


def check(cond, msg, detail=""):
    print(("ok   " if cond else "FAIL ") + msg)
    if not cond:
        FAILURES.append(msg)
        if detail:
            print("     " + detail[-1800:].replace("\n", "\n     "))


STUBS = {
    "sbatch": r'''#!/bin/bash
echo "sbatch $* | LIK_ROOT=${LIK_ROOT:-} EXPECT_MANIFEST_SHA=${EXPECT_MANIFEST_SHA:-UNSET} IMAGE_SHA256=${IMAGE_SHA256:-} EXPECT_GPU=${EXPECT_GPU:-} PROCS=${PROCS:-} MANIFEST=${MANIFEST:-} TMPD=${APPTAINER_TMPDIR:-} FLOW=${FLOW_BUNDLE:-}/${FLOW_SOURCE:-}/${FLOW_RUN:-}/${FLOW_BATCH:-}/${FLOW_STEP:-}/${FLOW_ARGS:-}" >> $S/sbatch.log
echo 4242
''',
    "squeue": r'''#!/bin/bash
# `-o %L`: time left ($S/timeleft, default 10:00:00). Like Slurm, `-j <array master id>` ($S/array_master) lists
# EVERY task of the array (two lines here), while `-j <array>_<task>` or a per-task id gives one; $S/squeue_L_empty
# makes it answer nothing. `-j N -o %T`: the state recorded in $S/jobstate/N (none: not in the queue).
args="$*"; j=; while [ $# -gt 0 ]; do [ "$1" = -j ] && j=$2; shift; done
echo "$j | $args" >> $S/squeue.log
case "$args" in
  *%L*) [ -f $S/squeue_L_empty ] && exit 0
        tl=$(cat $S/timeleft 2>/dev/null || echo 10:00:00)
        echo "$tl"; [ -f $S/array_master ] && [ "$j" = "$(cat $S/array_master)" ] && echo "$tl" ;;
  *%T*) cat $S/jobstate/$j 2>/dev/null ;;
  *%j*) cat $S/myqueue 2>/dev/null ;;
esac
exit 0
''',
    "nvidia-smi": '#!/bin/bash\n[ -f $S/gpu_broken ] && { echo "Failed to initialize NVML: Driver/library version mismatch"; exit 9; }\n'
                  'echo "NVIDIA L40S, 580.0, 00000000:01:00.0"\n',
    "scontrol": r'''#!/bin/bash
# `show job -o <id>`: one record whose ExcNodeList is $S/excnodes ((null) without it); `show hostnames <list>`:
# a plain comma list, one per line; `update ... ExcNodeList=X`: stores X, or fails if $S/scontrol_update_fail exists.
echo "scontrol $*" >> $S/scontrol.log
case "$1 $2" in
  "show job") echo "JobId=$4 ArrayJobId=$4 ExcNodeList=$(cat $S/excnodes 2>/dev/null || echo '(null)') Partition=p" ;;
  "show hostnames") echo "$3" | tr ',' '\n' ;;
  update*) [ -f $S/scontrol_update_fail ] && { echo "slurm_update error: Job is no longer pending execution"; exit 1; }
           for a; do case "$a" in ExcNodeList=*) echo "${a#ExcNodeList=}" > $S/excnodes ;; esac; done ;;
esac
''',
    "apptainer": r'''#!/bin/bash
echo "apptainer $*" >> $S/apptainer.log
[ "$1" = --version ] && { echo "apptainer version 1.5.3"; exit 0; }
shift   # exec
while [[ "$1" == -* ]]; do case "$1" in --env) export "$2"; shift 2;; --bind) shift 2;; *) shift;; esac; done
shift   # the image
cmd=("$@")
[ "${cmd[0]}" = env ] && { shift_env=1; }
[ "${cmd[0]}" = /opt/lik/venv/bin/python ] && cmd[0]=$S/fake_py
[ "${cmd[0]}" = env ] && { cmd=("${cmd[@]:2}"); cmd[0]=$S/fake_py; }
export TEST_PYTHON=$S/fake_py
exec "${cmd[@]}"
''',
    "fake_py": r'''#!/bin/bash
[ "$1" = -u ] && shift
case "$1" in *gpu_check.py) exit 0 ;; -) cat >/dev/null; exit 0 ;; esac
shift
tag=; while [ $# -gt 0 ]; do [ "$1" = --tag ] && tag=$2; shift; done
echo "start $tag restart=${SLURM_RESTART_COUNT:-} job=${SLURM_JOB_ID:-}" >> $S/ran.log
[ -z "${SLOW_ITEM:-}" ] || [ "$tag" != "${SLOW_ITEM}" ] || { touch $S/slow.started; sleep 25; }
d=$LEARNED_IK_ROOT/repo/results/fake/benchmark/$tag; mkdir -p $d; echo '{"records": []}' > $d/summary.json
echo "end $tag" >> $S/ran.log
''',
    "ssh_stub": r'''
cs_status() { [ ! -e $S/down ]; }
cs_run() { cs_status || return 255; echo "run: $*" >> $S/calls.log
  env -i HOME=$H USER=tcohn PATH="$S/bin:/usr/bin:/bin" TMPDIR=$S/tmp S=$S bash -c "$1"; }
cs_rsync() { echo "rsync $*" >> $S/calls.log; local a args=(); for a in "$@"; do args+=("${a#$CS_DEST:}"); done; $REALRSYNC "${args[@]}"; }
''',
}


class Fx:
    def __init__(self):
        self.S = tempfile.mkdtemp(prefix="csail_")
        self.H, self.R, self.bin = self.S + "/home", self.S + "/repo", self.S + "/bin"
        self.CSR = self.S + "/data/scratch/tcohn/learned-ik"
        for d in (self.H, self.bin, self.S + "/tmp", self.S + "/xdg", self.S + "/jobstate", self.CSR, self.CSR + "/images"):
            os.makedirs(d)
        for n, body in STUBS.items():
            body = body.replace("$S", self.S)
            if n == "ssh_stub":
                p = f"{self.S}/csail_ssh_stub.sh"
                body = body.replace("$H", self.H).replace("$REALRSYNC", REALRSYNC).replace("$CS_DEST", DEST)
            elif n == "fake_py":
                p = f"{self.S}/fake_py"
            else:
                p = f"{self.bin}/{n}"
            open(p, "w").write(body)
            os.chmod(p, 0o755)
        os.makedirs(self.R + "/cluster")
        shutil.copy(REPO + "/cluster/verify_staged_tree.sh", self.R + "/cluster/")
        shutil.copy(REPO + "/cluster/run_items.sh", self.R + "/cluster/")
        shutil.copytree(REPO + "/cluster/csail", self.R + "/cluster/csail", ignore=shutil.ignore_patterns("__pycache__"))
        os.makedirs(self.R + "/src")
        os.makedirs(self.R + "/scripts")
        self.write("src/a.py", "print('a')\n")
        self.write("scripts/fake_bench.py", "print('never run: the fake python stands in')\n")
        self.write("cluster/m_two.txt", "# two\ni1|-|scripts/fake_bench.py|--tag i1\n")
        self.write("cluster/m_six.txt", "".join(f"i{k}|-|scripts/fake_bench.py|--targets 1 --tag i{k}\n" for k in range(1, 7)))
        self.write(".gitignore", "logs/\nresults/\n")
        self.git("init", "-q")
        self.commit("A")
        open(self.S + "/img.sif", "wb").write(b"fake image")
        self.imgsha = subprocess.run(["sha256sum", self.S + "/img.sif"], capture_output=True, text=True).stdout.split()[0]
        shutil.copy(self.S + "/img.sif", self.CSR + "/images/img.sif")
        os.makedirs(self.R + "/logs/staged", exist_ok=True)
        open(self.R + "/logs/staged/csail-image-img.sha256", "w").write(f"{self.imgsha}  img.sif\n")

    def env(self, **kw):
        e = dict(os.environ, PATH=self.bin + ":" + os.environ["PATH"], HOME=self.H, XDG_RUNTIME_DIR=self.S + "/xdg",
                 TMPDIR=self.S + "/tmp", CS_DEST=DEST, CS_ROOT=self.CSR, CSAIL_ROOT_PREFIX=self.S + "/data",
                 CSAIL_SSH_SH=self.S + "/csail_ssh_stub.sh", S=self.S, REALRSYNC=REALRSYNC)
        ## SLURM*: on a real compute node the suite itself runs inside a job, whose name, node and array must not reach the scripts under test.
        for k in ["SSH_AUTH_SOCK", "SSH_AGENT_PID", "EXPECT_MANIFEST_SHA", "STAGE_SUBDIR", "GPU", "EXCLUDE_NODES"] + [k for k in e if k.startswith("SLURM")]:
            e.pop(k, None)
        e.update(kw)
        return e

    def write(self, rel, text):
        os.makedirs(os.path.dirname(f"{self.R}/{rel}"), exist_ok=True)
        open(f"{self.R}/{rel}", "w").write(text)

    def git(self, *a):
        return subprocess.run(["git", "-C", self.R, "-c", "user.name=t", "-c", "user.email=t@t", *a],
                              capture_output=True, text=True, check=True).stdout.strip()

    def commit(self, msg):
        self.git("add", "-A")
        self.git("commit", "-q", "--allow-empty", "-m", msg)
        return self.git("rev-parse", "HEAD")

    def run(self, cmd, cwd=None, **kw):
        p = subprocess.run(["bash", "-c", cmd], cwd=cwd or self.R, env=self.env(**kw), capture_output=True, text=True,
                           timeout=120)
        return p.returncode, p.stdout + p.stderr

    def script(self, name, *args, **kw):
        return self.run("bash cluster/csail/%s %s" % (name, " ".join(args)), **kw)

    def c12(self):
        return self.git("rev-parse", "HEAD")[:12]

    def root(self):
        return f"{self.CSR}/roots/{self.c12()}"

    def log(self, name):
        p = f"{self.S}/{name}"
        return open(p).read().splitlines() if os.path.exists(p) else []

    def clear(self, name):
        open(f"{self.S}/{name}", "w").close()

    def close(self):
        subprocess.run(["pkill", "-f", self.S], capture_output=True)
        shutil.rmtree(self.S, ignore_errors=True)


def spool(fx, name):
    """Slurm runs a COPY of the batch script from its spool dir (a bug that cost job 3204676: BASH_SOURCE-relative
    paths break). Every job payload is run from such a copy here, never in place."""
    d = tempfile.mkdtemp(dir=fx.S, prefix="spool_")
    shutil.copy(f"{fx.root()}/repo/cluster/csail/{name}", d + "/slurm_script")
    return d + "/slurm_script"


def expect(name, res, rc, *msgs, absent=()):
    got, out = res
    check(got == rc and all(m in out for m in msgs) and not any(a in out for a in absent), name,
          f"rc={got} (want {rc}); wanted {msgs}; unwanted {absent}\n{out}")


def staged(fx):
    r = fx.script("stage.sh")
    check(r[0] == 0 and "matches the laptop manifest" in r[1], "setup: stage.sh succeeds and verifies", r[1])
    return r


def t_stage():
    fx = Fx()
    try:
        e = fx.env()
        check(all(shutil.which(t, path=e["PATH"]) == f"{fx.bin}/{t}" for t in ("sbatch", "squeue", "apptainer", "nvidia-smi")),
              "guard: sbatch, squeue, apptainer, nvidia-smi resolve to the stubs")
        check(subprocess.run(r"grep -nE '(^|[ ;|(`\"=])/[A-Za-z0-9_./-]*/(ssh|rsync|scp)([ ;|)`\"]|$)|(^|[ ;|(`\"])(scp|ssh) ' "
                             f"{REPO}/cluster/csail/*.sh", shell=True, capture_output=True, text=True).returncode == 1,
              "guard: no csail script calls ssh/scp/rsync directly or by absolute path (only cs_run / cs_rsync)")
        check(subprocess.run(f"grep -n 'cs_open' {REPO}/cluster/csail/*.sh | grep -v '^[^:]*:[0-9]*:#'", shell=True,
                             capture_output=True, text=True).returncode == 1, "guard: no csail script calls cs_open")
        fx.write("src/dirty.py", "x\n")
        r = fx.script("stage.sh")
        expect("dirty tree is refused", r, 6, "REFUSING: the working tree is not clean")
        check(not any(c.startswith("rsync") for c in fx.log("calls.log")), "a refused stage makes NO rsync call")
        os.remove(fx.R + "/src/dirty.py")
        r = staged(fx)
        root = fx.root()
        commit = fx.git("rev-parse", "HEAD")
        check(open(root + "/repo/.staged-commit").read().strip() == commit, "the full commit hash is written into the tree")
        check(all(os.path.isdir(f"{root}/{d}") for d in ("state", "results", "logs", "manifests")), "root layout created")
        check(os.path.exists(f"{fx.R}/logs/staged/csail-{fx.c12()}.sha256"), "the laptop keeps the manifest")
        # a changed file: every submit script refuses (STOP), makes no sbatch call
        fx.clear("sbatch.log")
        open(root + "/repo/src/a.py", "a").write("# tampered\n")
        r = fx.script("submit_check.sh", "img", GPU="rtx3090")
        expect("a changed file in the cluster tree is STOP", r, 1, STOP)
        check(not fx.log("sbatch.log"), "no sbatch after STOP")
        staged(fx)  # restores (content pass)
        open(root + "/repo/evil.py", "w").write("print('x')\n")
        r = fx.script("submit_check.sh", "img", GPU="rtx3090")
        expect("an unlisted code file in the tree is STOP", r, 1, STOP, "unlisted CODE file")
        os.remove(root + "/repo/evil.py")
        open(fx.S + "/down", "w").close()
        r = fx.script("submit_check.sh", "img", GPU="rtx3090")
        expect("a down connection is 'cannot verify', not a pass", r, 75, "shared CSAIL connection is down")
    finally:
        fx.close()


def t_submit():
    fx = Fx()
    try:
        staged(fx)
        sb = lambda: fx.log("sbatch.log")  # noqa: E731
        r = fx.script("submit.sh", "cluster/m_six.txt", "img")
        expect("GPU unset is refused (a campaign pins ONE GPU type)", r, 1, "GPU", absent=("submitted",))
        r = fx.script("submit.sh", "cluster/m_six.txt", "img", GPU="locomotion-h200")
        expect("the lab node's partition is not a GPU kind", r, 2, "unknown GPU kind")
        check(not sb(), "no sbatch for either refusal")
        r = fx.script("submit.sh", "cluster/m_six.txt", "img", "3", GPU="l40s")
        expect("l40s submit succeeds", r, 0, "JOB=4242", "PLAN:")
        line = sb()[0]
        for tok in ("--array=0-2%3", "--requeue", "--open-mode=append", "-A csail", "-p csail-shared-l40s",
                    "-q shared-if-available", "--constraint=nvidia_l40s", "--gpus=1", "--time=1-00:00:00", "--job-name=lik_m_six_",
                    f"--chdir={fx.root()}", f"--output={fx.root()}/logs/%x-%A_%a.out", "PROCS=1", "EXPECT_GPU=L40S",
                    "MANIFEST=cluster/m_six.txt", f"IMAGE_SHA256={fx.imgsha}", "/cluster/csail/job.sh"):
            check(tok in line, f"sbatch carries {tok}", line)
        check("--export" not in line and "tedrake" not in line and "locomotion-h200" not in line, "no --export, no lab node")
        check("EXPECT_MANIFEST_SHA=UNSET" not in line, "the manifest hash is anchored into the job")
        check(open(fx.root() + "/state/m_six/HARDWARE").read().strip() == "l40s", "HARDWARE recorded")
        r = fx.script("submit.sh", "cluster/m_six.txt", "img", GPU="a100")
        expect("a second GPU kind for the same campaign is refused", r, 5, "never mixes GPU types")
        check(len(sb()) == 1, "and makes no sbatch call")
        # h200: the lab node is excluded; recorded bad nodes and EXCLUDE_NODES join the one --exclude
        # jobs before the hostname -s fix logged the FQDN (torralba-3090-1.csail.mit.edu): it must still be excluded
        open(fx.CSR + "/bad_nodes.log", "w").write("2026-11-26 node-bad.csail.mit.edu job 9: nvidia-smi failed\n2026-12-28 gpu19-1.drl job 10: cuInit 999\n")
        r = fx.script("submit.sh", "cluster/m_two.txt", "img", "1", GPU="h200", EXCLUDE_NODES="nodeX")
        expect("h200 submit succeeds", r, 0, "JOB=4242")
        line = sb()[1]
        check("-A csail -p csail-shared-h200" in line and "--exclude=tedrake-h200-1,gpu19-1.drl,node-bad,nodeX" in line and line.count("--exclude") == 1,
              "h200 (csail-shared-h200 since the 2026-12 rename) excludes the lab node, the recorded bad nodes (one with a dot in its Slurm name) and the caller's list", line)
        r = fx.script("submit.sh", "cluster/m_six.txt", "img", "1", GPU="csail-h200")
        expect("csail-h200 uses -A csail -p csail-shared-h200 (HARDWARE blocks it for m_six)", r, 5)
        r = fx.run("bash -c '. cluster/csail/csail_common.sh; . cluster/csail/csail_submit.sh; for k in v100 h100; do csail_gpu_args $k; csail_gpu_regex $k; done'")
        check("-A csail -p csail-shared-v100" in r[1] and "V100\n" in r[1] and "--constraint=nvidia_h100_80gb_hbm3" in r[1] and "H100\n" in r[1], "V100 and H100 are known kinds", r[1])
        fx.write("cluster/m_c.txt", "i1|-|scripts/fake_bench.py|--tag i1\n")
        fx.commit("manifest c")
        staged(fx)
        r = fx.script("submit.sh", "cluster/m_c.txt", "img", "1", GPU="csail-h200")
        check(r[0] == 0 and "-A csail -p csail-shared-h200" in sb()[-1] and "--exclude=tedrake-h200-1" in sb()[-1]
              and sb()[-1].count("tedrake") == 1, "csail-h200 plan, the lab node excluded", r[1] + sb()[-1])
        # the helper refuses lab-node words outright
        r = fx.run('. cluster/csail/csail_common.sh && csail_refuse_lab_node "-p locomotion-h200 -q locomotion-low"; echo rc=$?')
        check("rc=1" in r[1], "csail_refuse_lab_node refuses locomotion-h200", r[1])
        for part in ("csail-shared-h200", "vision-shared-h200"):
            r = fx.run(f'. cluster/csail/csail_common.sh && csail_refuse_lab_node "-p {part}"; echo rc=$?')
            check("rc=1" in r[1], f"csail_refuse_lab_node refuses {part} without the exclusion", r[1])
        for kind in ("rtx3090", "rtx4090", "l40s", "a100", "h200", "csail-h200"):
            r = fx.run(f'. cluster/csail/csail_common.sh && csail_gpu_args {kind}')
            check(r[0] == 0 and "vision-shared" not in r[1] and "-p csail-shared-" in r[1], f"{kind} maps to a csail-shared partition", r[1])
        r = fx.script("submit.sh", "cluster/nonexistent.txt", "img", GPU="l40s")
        expect("an untracked manifest is refused", r, 2, "not tracked")
        fx.write("cluster/untracked.txt", "i|-|x|--tag i\n")
        r = fx.script("submit.sh", "cluster/untracked.txt", "img", GPU="l40s")
        expect("an uncommitted manifest is refused (dirty tree first)", r, 2)
        # MAX_RUNNING throttles the array separately from its size (default: = tasks, as above)
        os.remove(f"{fx.R}/cluster/untracked.txt")
        n = len(sb())
        for bad in ("0", "5", "x"):
            r = fx.script("submit.sh", "cluster/m_six.txt", "img", "4", GPU="l40s", MAX_RUNNING=bad)
            expect(f"MAX_RUNNING={bad} with 4 tasks is refused", r, 2, "MAX_RUNNING", absent=("submitted",))
        check(len(sb()) == n, "and makes no sbatch call")
        r = fx.script("submit.sh", "cluster/m_six.txt", "img", "4", GPU="l40s", MAX_RUNNING="2")
        expect("MAX_RUNNING=2 with 4 tasks submits", r, 0, "JOB=4242", "array 0-3%2")
        check("--array=0-3%2" in sb()[-1], "sbatch carries --array=0-3%2", sb()[-1])
    finally:
        fx.close()


def job_env(fx, sid, restart, **kw):
    ## ITEM_TIMEOUT 90, not 60: run_items.sh refuses an item with under 60 s of its budget left, so at 60 one tick of the clock
    ## between the claim and the start lost the item, on slow nodes now and then (job 6675204, 2026-12-29).
    return fx.env(LIK_ROOT=fx.root(), LIK_CS_ROOT=fx.CSR, IMAGE=fx.CSR + "/images/img.sif", IMAGE_SHA256=fx.imgsha,
                  EXPECT_GPU="L40S", MANIFEST="cluster/m_six.txt", ITEM_TIMEOUT="90",
                  SLURM_JOB_ID=str(sid), SLURM_RESTART_COUNT=str(restart), SLURM_JOB_PARTITION="csail-shared-l40s",
                  SLURM_JOB_NODELIST="nodeA", CUDA_VISIBLE_DEVICES="GPU-abc", LIK_TMP_BASE=fx.S + "/tmp", **kw)


def seed_claim(fx, item, owner_job):
    d = f"{fx.root()}/state/m_six/{item}.claim"
    os.makedirs(d)
    open(d + "/owner", "w").write(f"host_p0 2026-11-26T00:00:00+00:00 {owner_job}\n".replace(" \n", "\n"))


def t_job():
    fx = Fx()
    try:
        r = staged(fx)
        sha = [ln for ln in r[1].splitlines() if ln.startswith("EXPECT_MANIFEST_SHA=")][0].split("=")[1]
        st = f"{fx.root()}/state/m_six"
        os.makedirs(st)
        open(fx.S + "/jobstate/777", "w").write("PENDING\n")     # a preempted job waiting in the queue
        open(fx.S + "/jobstate/888", "w").write("RUNNING\n")     # a live sibling
        seed_claim(fx, "i1", 777)
        seed_claim(fx, "i2", 888)
        seed_claim(fx, "i3", 500)                                 # this job's own, from the killed attempt
        seed_claim(fx, "i4", "")                                  # a hand-made claim, no job id
        open(st + "/i6.done", "w").close()
        os.makedirs(st + "/i6.claim")
        env = job_env(fx, 500, 1, EXPECT_MANIFEST_SHA=sha)
        p = subprocess.run(["bash", spool(fx, "job.sh")], env=fx.env(**env), capture_output=True, text=True, timeout=120)
        out = p.stdout + p.stderr
        check(p.returncode == 0 and "NOTHING CLAIMED" not in out, "job.sh exits 0, no NOTHING CLAIMED marker", out)
        ran = [ln.split()[1] for ln in fx.log("ran.log") if ln.startswith("start")]
        check(sorted(ran) == ["i1", "i3", "i5"], "ran exactly i1 (dead PENDING owner), i3 (own stale claim), i5 (free)", str(ran) + out[-1500:])
        check(all(os.path.exists(f"{st}/{i}.done") for i in ("i1", "i3", "i5")), "those are marked done")
        lib = open(os.path.join(REPO, "cluster/csail/job_lib.sh")).read()
        check(lib.find("\nulimit -c 0\n") != -1 and lib.find("\nulimit -c 0\n") < lib.find("lik_need() {"),
              "job_lib.sh sets ulimit -c 0 at source time (no core files on /data, 2026-12-11)")
        for f in ("job.sh", "check_job.sh"):
            src = open(os.path.join(REPO, "cluster/csail", f)).read()
            i = src.find('. "$HERE/job_lib.sh"')
            check(i != -1 and i < src.find("lik_start"), f"{f} sources job_lib.sh (so ulimit -c 0) before its first step")
        check(os.path.isdir(f"{st}/i2.claim") and not os.path.exists(f"{st}/i2.done"), "a RUNNING owner's claim is left alone")
        check(os.path.isdir(f"{st}/i4.claim") and "i4" not in ran, "an owner-less claim is never touched")
        check("released 2 stale claim(s)" in out, "released exactly the two stale claims", out[-1500:])
        check(os.path.isdir(f"{fx.root()}/results/fake/benchmark/i1"), "finished items are published under results/")
        mr = open(f"{fx.root()}/logs/500/machine.a1.txt").read()
        check("gpu: NVIDIA L40S" in mr and "cpu:" in mr and "host " in mr, "the machine record names node, GPU and CPU model", mr)
        check(os.path.exists(f"{fx.root()}/logs/500/a1.worker_0.log"), "the worker log is copied next to the results")
        # a GPU of the wrong kind fails closed
        r = subprocess.run(["bash", spool(fx, "job.sh")], env=fx.env(**dict(env, EXPECT_MANIFEST_SHA="0" * 64)),
                           capture_output=True, text=True)
        check(r.returncode == 1 and STOP in r.stdout + r.stderr, "a job whose manifest hash is not the anchored one is STOP")
        r = subprocess.run(["bash", spool(fx, "job.sh")], env=fx.env(**dict(env, IMAGE_SHA256="1" * 64)),
                           capture_output=True, text=True)
        check(r.returncode == 1 and "the image" in r.stdout + r.stderr and "STOP" in r.stdout + r.stderr, "an image that hashes otherwise is STOP")
    finally:
        fx.close()


def t_preempt():
    """SIGTERM mid-item (a preemption), then the same job id restarts: the stale claim is released, the item runs."""
    fx = Fx()
    try:
        r = staged(fx)
        sha = [ln for ln in r[1].splitlines() if ln.startswith("EXPECT_MANIFEST_SHA=")][0].split("=")[1]
        env = fx.env(**job_env(fx, 600, 0, EXPECT_MANIFEST_SHA=sha, SLOW_ITEM="i2"))
        p = subprocess.Popen(["bash", spool(fx, "job.sh")], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for _ in range(300):
            if os.path.exists(fx.S + "/slow.started"):
                break
            time.sleep(0.1)
        check(os.path.exists(fx.S + "/slow.started"), "the slow item i2 is running")
        p.send_signal(signal.SIGTERM)
        out = p.communicate(timeout=60)[0]
        check(p.returncode == 143 and "SIGTERM" in out, "SIGTERM: job exits 143 after saving logs", f"rc={p.returncode}\n{out[-800:]}")
        st = f"{fx.root()}/state/m_six"
        check(os.path.isdir(st + "/i2.claim") and not os.path.exists(st + "/i2.done"), "the killed attempt left i2 claimed and unfinished (the trap)")
        check(os.path.exists(f"{fx.root()}/logs/600/a0.worker_0.log"), "attempt 0's worker log was saved")
        subprocess.run(["pkill", "-f", fx.S + "/fake_py"], capture_output=True)
        subprocess.run(["pkill", "-f", "sleep 25"], capture_output=True)
        fx.clear("ran.log")
        env2 = fx.env(**job_env(fx, 600, 1, EXPECT_MANIFEST_SHA=sha))      # requeued: same id, RESTART_COUNT 1
        p2 = subprocess.run(["bash", spool(fx, "job.sh")], env=env2, capture_output=True, text=True, timeout=120)
        o2 = p2.stdout + p2.stderr
        ran = [ln.split()[1] for ln in fx.log("ran.log") if ln.startswith("start")]
        check(p2.returncode == 0 and "released stale claim i2" in o2 and "i2" in ran, "the requeued attempt releases i2 and re-runs it", o2[-1500:])
        check(all(os.path.exists(f"{st}/i{k}.done") for k in range(1, 7)), "every item ends done (nothing orphaned)")
    finally:
        fx.close()


def t_collect():
    fx = Fx()
    try:
        staged(fx)
        root = fx.root()
        os.makedirs(f"{root}/results/fake/benchmark/t1")
        open(f"{root}/results/fake/benchmark/t1/summary.json", "w").write('{"records": []}\n')
        os.makedirs(f"{root}/logs/9")
        open(f"{root}/logs/9/machine.a0.txt", "w").write("host n\n")
        r = fx.script("collect.sh", COLLECT_PYTHON="/bin/true")
        expect("collect extracts plain files", r, 0, "extracted to")
        stg = [d for d in os.listdir(fx.R + "/results/_cluster_staging")]
        got = os.path.exists(f"{fx.R}/results/_cluster_staging/{stg[0]}/results/fake/benchmark/t1/summary.json")
        check(got, "the run directory arrived in staging", str(stg))
        check(os.path.exists(f"{fx.R}/results/_csail/{fx.c12()}") and any(
            "machine.a0.txt" in fs for _, _, fs in os.walk(f"{fx.R}/results/_csail")), "logs are kept under results/_csail/")
        os.symlink("/etc/passwd", f"{root}/results/fake/benchmark/t1/evil")
        shutil.rmtree(fx.R + "/results/_cluster_staging")
        r = fx.script("collect.sh", COLLECT_PYTHON="/bin/true")
        expect("an archive holding a symlink is refused, nothing extracted", r, 4, "STOP", "not plain files")
        left = [f for _, _, fs in os.walk(fx.R + "/results/_cluster_staging") for f in fs]
        check("evil" not in left and "summary.json" not in left, "nothing was extracted", str(left))
    finally:
        fx.close()


BUILD_APPTAINER = r"""#!/bin/bash
echo "apptainer $*" >> $S/apptainer.log
case "$1" in
  --version) echo "apptainer version 1.5.5" ;;
  build) n=$#; out=${@:$n-1:1}; echo fake-image > "$out"; echo "INFO: built" ;;
  exec) shift 2
        case "$*" in
          "cat /opt/lik/freeze.txt") echo "torch==2.14.0+cu126" ;;
          "cat /opt/lik/drake/share/doc/drake/VERSION.TXT") echo "1.58.0 09bc913cf1af0cdde31073d5f1f7f66ca35ee0d8" ;;
          *) echo "unexpected exec: $*" >&2; exit 9 ;;
        esac ;;
esac
"""


def light_stand_ins(fx):
    """For jobs that need no image: a stand-in uv, fetched by a stand-in curl (its own hash pinned in the scratch copy), and a stand-in python."""
    os.makedirs(fx.R + "/cluster/engaging")
    for f in ("light_env.sh", "flow_one_gpu.sh", "engaging/constraints.txt"):
        shutil.copy(f"{REPO}/cluster/{f}", f"{fx.R}/cluster/{f}")
    os.makedirs(fx.S + "/uvdir/uv-x86")
    for path, body in ((fx.S + "/uvdir/uv-x86/uv", '#!/bin/bash\necho "uv $*" >> %s/uv.log\n[ "$1" != venv ] || { d="${@: -1}"; mkdir -p "$d/bin"; cp %s/flow_py "$d/bin/python"; }\n' % (fx.S, fx.S)),
                       (fx.S + "/flow_py", '#!/bin/bash\n[ "$1" != - ] || { cat > /dev/null; exit 0; }\necho "py $*" >> %s/flow_py.log\ncase "$*" in *RegisterBundle*) echo "noise on import"; echo robot_n1 ;; *pick_flow_checkpoint*) echo "best: step 4, held-out NLL -1.5" ;; esac\n' % fx.S),
                       (fx.bin + "/curl", '#!/bin/bash\nwhile [ $# -gt 0 ]; do [ "$1" = -o ] && out=$2; shift; done\n[ -f %s/bad_uv ] && echo tampered > "$out" || cp %s/uv.tar.gz "$out"\n' % (fx.S, fx.S))):
        open(path, "w").write(body)
        os.chmod(path, 0o755)
    subprocess.run(["tar", "-czf", fx.S + "/uv.tar.gz", "-C", fx.S + "/uvdir", "uv-x86"], check=True)
    sha = subprocess.run(["sha256sum", fx.S + "/uv.tar.gz"], capture_output=True, text=True).stdout.split()[0]
    light = open(fx.R + "/cluster/light_env.sh").read()
    pinned = re.search(r"^LIGHT_UV_SHA=([0-9a-f]{64})", light, re.M).group(1)
    fx.write("cluster/light_env.sh", light.replace(pinned, sha))


def t_flow():
    """Flow training without the image: what submit_flow.sh submits and refuses, and the payload start to end with a
    stand-in uv (fetched by a stand-in curl, its own hash pinned in the scratch copy) and a stand-in python."""
    fx = Fx()
    try:
        light_stand_ins(fx)
        fx.write("models/marker_fk/n1/bundle.json", "{}\n")
        fx.commit("flow")
        staged(fx)
        kw = dict(GPU="rtx6000ada", FLOW_BUNDLE="n1", FLOW_RUN="b1_n6", FLOW_STEP="9", FLOW_ARGS="--max_steps=9,--nb_nodes=6")
        expect("flow: a model whose weights were not staged is refused", fx.script("submit_flow.sh", **kw), 4, "weights are not in the staged tree")
        root = fx.root()
        open(root + "/repo/models/marker_fk/n1/fk.npz", "w").write("weights")
        fx.clear("sbatch.log")
        r = fx.script("submit_flow.sh", **kw)
        line = (fx.log("sbatch.log") or [""])[-1]
        check(r[0] == 0 and all(w in line for w in ("-p csail-shared-rtx6000ada", "--constraint=nvidia_rtx_6000_ada_generation", "--requeue", "--gpus=1 ",
              "--job-name=lik_flow_b1_n6_", "FLOW=n1/network/b1_n6/2048/9/--max_steps=9,--nb_nodes=6")) and "--export" not in line,
              "flow: one preemptible GPU of the kind asked for, resumable, with the run's settings whole", r[1] + line)
        open(fx.S + "/myqueue", "w").write("77 lik_flow_b1_n6_153000\n78 lik_flow_other_153000\n")
        fx.clear("sbatch.log")
        expect("flow: a second job on a run still in the queue is refused", fx.script("submit_flow.sh", **kw), 4, "job 77 already trains b1_n6")
        check(not fx.log("sbatch.log"), "no sbatch after that refusal")
        # ---- the payload
        man = subprocess.run(f"sha256sum < {root}/repo/.staged-manifest.sha256", shell=True, capture_output=True, text=True).stdout.split()[0]
        env = dict(LIK_ROOT=root, LIK_CS_ROOT=fx.CSR, EXPECT_MANIFEST_SHA=man, EXPECT_GPU="L40S", SLURM_JOB_ID="900", SLURM_RESTART_COUNT="1",
                   LIK_TMP_BASE=fx.S + "/tmp", LIK_TMP_NEED_GB="0", FLOW_BUNDLE="n1", FLOW_SOURCE="network", FLOW_RUN="b1_n6", FLOW_BATCH="2048",
                   FLOW_STEP="9", FLOW_ARGS="--max_steps=9,--nb_nodes=6")
        run_dir = fx.CSR + "/train/b1_n6"
        open(fx.S + "/bad_uv", "w").close()
        expect("flow job: an installer with another hash stops the job before it runs", fx.run(f"bash {spool(fx, 'flow_job.sh')}", cwd=root, **env), 7,
               "STOP: uv is not the pinned one")
        check(not fx.log("uv.log") and not fx.log("flow_py.log"), "flow job: nothing of that installer ran")
        os.remove(fx.S + "/bad_uv")
        r = fx.run(f"bash {spool(fx, 'flow_job.sh')}", cwd=root, **env)
        check(r[0] == 0 and os.path.exists(run_dir + "/DONE") and "L40S" in open(run_dir + "/hardware.log").read(),
              "flow job: reaches its end, writes the run's sentinel and records the GPU", r[1])
        uv, py = "\n".join(fx.log("uv.log")), "\n".join(fx.log("flow_py.log"))
        check("torch==2.14.0+cu126" in uv and f"-c {root}/repo/cluster/engaging/constraints.txt" in uv and "--no-deps jrl @ git+" in uv,
              "flow job: installs the pinned packages under the images' constraints", uv)
        for want, why in ((f"build_flow_dataset.py --bundle {root}/repo/models/marker_fk/n1 --source network --training-set-size 25000000", "draws the full dataset"),
                          (f"train_ddp --robot_name=robot_n1 --run_dir={run_dir} --ckpt_path=auto --num_nodes=1 --gpus_per_node=1 --batch_size=2048 --disable_wandb --max_steps=9 --nb_nodes=6",
                           "trains on one GPU, resuming from the run's own checkpoints"),
                          (f"convert_pkl_to_npz.py {run_dir}/export/robot_n1__n6__step9.pkl", "exports the asked step as npz")):
            check(want in py, "flow job: " + why, py)
        check(not os.listdir(fx.S + "/tmp") or not any(d.startswith("lik_900") for d in os.listdir(fx.S + "/tmp")), "flow job: its environment is gone from the node")
        fx.clear("flow_py.log")
        os.makedirs(fx.CSR + "/train/b3_n6/checkpoints")
        for step in (2, 4, 9):
            open(f"{fx.CSR}/train/b3_n6/checkpoints/ikflow-checkpoint-step={step}.ckpt", "w").close()
        r = fx.run(f"bash {spool(fx, 'flow_job.sh')}", cwd=root, **dict(env, FLOW_RUN="b3_n6", FLOW_STEP="best", FLOW_SOURCE="recording", FLOW_DATA="results/marker_fk/walks"))
        py = "\n".join(fx.log("flow_py.log"))
        check(r[0] == 0 and f"--source recording --data {root}/results/marker_fk/walks" in py and f"ikflow-checkpoint-step=4.ckpt {fx.CSR}/train/b3_n6/export/robot_n1__n6__stepbest.pkl" in py
              and os.listdir(fx.CSR + "/train/b3_n6/checkpoints") == ["ikflow-checkpoint-step=4.ckpt"], "flow job: a recording's best checkpoint is exported as stepbest, and only that one stays", r[1] + py)
        expect("flow job: a GPU of another kind stops it", fx.run(f"bash {spool(fx, 'flow_job.sh')}", cwd=root, **dict(env, EXPECT_GPU="A100", FLOW_RUN="b2_n6")), 1,
               "not A100")
    finally:
        fx.close()


def t_fits():
    """Network fits without the image: what submit_fits.sh submits and refuses, and the payload start to end."""
    fx = Fx()
    try:
        light_stand_ins(fx)
        fx.write("cluster/marker_fk_fits_two.txt", "# a list\na --data ../results/marker_fk/walks/w1 --n 5\nb --data ../results/marker_fk/walks/w2 --n 5\n")
        fx.commit("fits")
        staged(fx)
        root = fx.root()
        kw = dict(GPU="a100", FITS="marker_fk_fits_two.txt", GPUS="2")
        fx.clear("sbatch.log")
        for w in ("w1", "w2"):
            expect(f"fits: a list whose recording {w} is not in the tree is refused", fx.script("submit_fits.sh", **kw), 4, "no recording ../results/marker_fk/walks/" + w)
            os.makedirs(f"{root}/results/marker_fk/walks/{w}")
            for f in ("test.npz", "meta.json"):
                open(f"{root}/results/marker_fk/walks/{w}/{f}", "w").write("x")
        expect("fits: an untracked list is refused", fx.script("submit_fits.sh", **dict(kw, FITS="marker_fk_fits_none.txt")), 2, "not tracked")
        check(not fx.log("sbatch.log"), "no sbatch after a refusal")
        r = fx.script("submit_fits.sh", **kw)
        line = (fx.log("sbatch.log") or [""])[-1]
        check(r[0] == 0 and all(w in line for w in ("-p csail-shared-a100", "--requeue", "--nodes=1 --gpus=2 --cpus-per-task=16 --mem=96G", "--job-name=lik_fits_two_")),
              "fits: preemptible GPUs of one node, CPUs and memory by their number", r[1] + line)
        man = subprocess.run(f"sha256sum < {root}/repo/.staged-manifest.sha256", shell=True, capture_output=True, text=True).stdout.split()[0]
        env = dict(LIK_ROOT=root, LIK_CS_ROOT=fx.CSR, EXPECT_MANIFEST_SHA=man, EXPECT_GPU="L40S", SLURM_JOB_ID="901", LIK_TMP_BASE=fx.S + "/tmp", LIK_TMP_NEED_GB="0",
                   FITS="marker_fk_fits_two.txt", OUT="results/marker_fk/fits_motion", PER_GPU="4")
        r = fx.run(f"bash {spool(fx, 'fit_job.sh')}", cwd=root, **env)
        py = "\n".join(fx.log("flow_py.log"))
        check(r[0] == 0 and f"run_fits.py cluster/marker_fk_fits_two.txt --data {root}/results/marker_fk/data --out-root {root}/results/marker_fk/fits_motion --per-gpu 4" in py,
              "fits job: runs the list and reaches its end", r[1] + py)
        check(not os.path.isdir(fx.S + "/tmp") or not any(d.startswith("lik_901") for d in os.listdir(fx.S + "/tmp")), "fits job: its environment is gone from the node")
    finally:
        fx.close()


def t_dry_runs():
    """Dry run of the two other job payloads: bash -n on every script, then a stub run with a fake SLURM environment
    (real paths under a scratch dir, cwd = the --chdir target, apptainer/python/nvidia-smi/sbatch stubs). job.sh's own
    dry run is t_job. Each must reach its end without error (orchestrator rule, 2026-11-25: before EVERY submission)."""
    fx = Fx()
    try:
        for f in sorted(os.listdir(f"{REPO}/cluster/csail")):
            if f.endswith(".sh"):
                r = subprocess.run(["bash", "-n", f"{REPO}/cluster/csail/{f}"], capture_output=True, text=True)
                check(r.returncode == 0, f"bash -n {f}", r.stderr)
        # the .def's %post: arguments substituted, then bash -n; every {{ }} must have a %arguments default
        import re
        text = open(f"{REPO}/cluster/csail/learned-ik.def").read()
        dargs = dict(re.findall(r"^    ([A-Z0-9_]+)=(.*)$", text.split("%arguments")[1].split("%files")[0], re.M))
        used = set(re.findall(r"\{\{ (\w+) \}\}", text))
        check(used <= set(dargs), "every {{ VAR }} of the .def has a %arguments default", str(used - set(dargs)))
        post = re.sub(r"\{\{ (\w+) \}\}", lambda m: dargs.get(m.group(1), ""), text.split("%post\n")[1].split("\n%environment")[0])
        # build 4 died on `pip -c ...` ("no such option: -c": -c belongs to `pip install`): pip's own parser decides
        check(not re.search(r"\$PIP\w* +-c |PIPC", post) and re.search(r'pipc\(\) \{ \$PIP install -c /opt/lik/constraints.txt "\$@"; \}', post),
              "the constraints option is passed to `pip install` (function pipc), never to bare pip")
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-c", f"{REPO}/cluster/csail/constraints.txt", "--help"],
                           capture_output=True, text=True)
        check(r.returncode == 0 or "No module named pip" in r.stderr, "pip install -c <constraints> parses", r.stderr[-300:])
        pf = fx.S + "/post.sh"
        open(pf, "w").write(post)
        r = subprocess.run(["bash", "-n", pf], capture_output=True, text=True)
        check(r.returncode == 0, "bash -n of the .def's %post", r.stderr)
        check(os.path.exists(f"{REPO}/cluster/csail/constraints.txt") and "torch==2.14.0+cu126" in open(f"{REPO}/cluster/csail/constraints.txt").read()
              and not any(ln.startswith(("-e ", "jrl @", "nvidia-", "triton")) for ln in open(f"{REPO}/cluster/csail/constraints.txt")),
              "constraints.txt: image torch pin present; no editable/jrl/nvidia/triton lines")
        r = staged(fx)
        sha = [ln for ln in r[1].splitlines() if ln.startswith("EXPECT_MANIFEST_SHA=")][0].split("=")[1]
        root = fx.root()
        env = job_env(fx, 700, 0, EXPECT_MANIFEST_SHA=sha)
        p = subprocess.run(["bash", spool(fx, "check_job.sh")], env=fx.env(**env), cwd=root,
                           capture_output=True, text=True, timeout=120)
        check(p.returncode == 0 and "check OK" in p.stdout, "check_job.sh dry run reaches its end", p.stdout[-1200:] + p.stderr[-600:])
        check(open(f"{root}/check.700.DONE").read().strip() == "OK", "check sentinel says OK")
        # build_image_job.sh: a fake apptainer, and THIS fixture's .def pin edited to a fake tarball's sha
        fake_tar = fx.S + "/fake.tar.gz"
        open(fake_tar, "wb").write(b"fake drake")
        tsha = subprocess.run(["sha256sum", fake_tar], capture_output=True, text=True).stdout.split()[0]
        text = open(f"{REPO}/cluster/csail/learned-ik.def").read()
        old = [ln for ln in text.splitlines() if ln.startswith("    DRAKE_SHA256=")][0].split("=")[1].strip()
        fx.write("cluster/csail/learned-ik.def", text.replace(old, tsha))
        fx.commit("fixture pin")
        r = fx.script("stage.sh")
        sha2 = [ln for ln in r[1].splitlines() if ln.startswith("EXPECT_MANIFEST_SHA=")][0].split("=")[1]
        root = fx.root()
        open(f"{fx.bin}/apptainer", "w").write(BUILD_APPTAINER.replace("$S", fx.S))
        os.makedirs(fx.CSR + "/cache", exist_ok=True)
        shutil.copy(fake_tar, f"{fx.CSR}/cache/drake-1.58.0-noble.tar.gz")
        benv = fx.env(LIK_ROOT=root, LIK_CS_ROOT=fx.CSR, EXPECT_MANIFEST_SHA=sha2, SLURM_JOB_ID="701")
        p = subprocess.run(["bash", spool(fx, "build_image_job.sh")], env=benv, cwd=root,
                           capture_output=True, text=True, timeout=120)
        out = p.stdout + p.stderr
        done = [f for f in os.listdir(fx.CSR + "/images") if f.endswith(".DONE")]
        check(p.returncode == 0 and done and open(f"{fx.CSR}/images/{done[0]}").read().startswith("OK "),
              "build_image_job.sh dry run reaches its end", out[-1500:])
        check("APPTAINER_TMPDIR=" + fx.CSR + "/cache/apptainer-tmp-701" in out, "APPTAINER_TMPDIR/CACHEDIR are under the /data tree", out[-1500:])
        base = done[0][:-5] if done else "x"
        check(all(os.path.exists(f"{fx.CSR}/images/{base}{x}") for x in (".sif", ".sif.sha256", ".freeze.txt")),
              "sif, sha256 and freeze are written")
        bl = open(fx.S + "/apptainer.log").read()
        check("--build-arg DRAKE_TARBALL=" in bl and "--build-arg IKFLOW_SRC=" in bl and "--build-arg CONSTRAINTS=" in bl, "build passes the tarball and ikflow paths", bl)
        os.remove(f"{fx.CSR}/cache/drake-1.58.0-noble.tar.gz")
        open(f"{fx.bin}/curl", "w").write("#!/bin/bash\nexit 22\n")
        os.chmod(f"{fx.bin}/curl", 0o755)
        p = subprocess.run(["bash", spool(fx, "build_image_job.sh")], env=dict(benv, SLURM_JOB_ID="702"), cwd=root,
                           capture_output=True, text=True, timeout=120)
        check(p.returncode == 20 and "BUILD FAILED" in p.stdout + p.stderr, "an unfetchable pin fails with exit 20", p.stdout[-600:])
    finally:
        fx.close()


def t_build_submit():
    """build_image.sh submit: tig-cpu by default; with LOCAL_NODE the same job on that shared GPU node's own disk, preemptible."""
    fx = Fx()
    try:
        staged(fx)
        sb = lambda: "\n".join(fx.log("sbatch.log"))  # noqa: E731
        r = fx.script("build_image.sh", "submit")
        expect("a build is submitted to tig-cpu", r, 0, "submitted lik_build_")
        check("-p tig-cpu -q tig-main" in sb() and "--mem=26G" in sb() and "TMPD= " in sb() and "--requeue" not in sb(),
              "it is not preemptible and picks its own work folder", sb())
        fx.clear("sbatch.log")
        r = fx.script("build_image.sh", "submit", LOCAL_NODE="some-a100-1", LOCAL_PART="csail-shared-a100")
        expect("a build on a node's own disk is submitted", r, 0, "submitted lik_build_")
        check(all(w in sb() for w in ("-p csail-shared-a100", "--requeue", "--nodelist=some-a100-1", "TMPD=/tmp/lik_build_")) and "--gpus" not in sb(),
              "it is preemptible, on that node's /tmp, and asks for no GPU", sb())
        fx.clear("sbatch.log")
        expect("a node without its partition is refused", fx.script("build_image.sh", "submit", LOCAL_NODE="some-a100-1"), 2, "LOCAL_PART")
        expect("the lab node is refused", fx.script("build_image.sh", "submit", LOCAL_NODE="tedrake-h200-1", LOCAL_PART="csail-shared-h200"), 2, "lab node")
        check(not fx.log("sbatch.log"), "no sbatch after a refusal")
    finally:
        fx.close()


def t_guards():
    """The three guards of 2026-11-26: submit.sh refuses a walltime that cannot fit ITEM_TIMEOUT + 300; every array
    task reads ITS end time (the master-id task once read none and claimed without limit); a task that claims
    nothing while items remain exits 4 loudly and poll.sh flags it, while an empty tail stays quiet."""
    fx = Fx()
    try:
        r = staged(fx)
        sha = [ln for ln in r[1].splitlines() if ln.startswith("EXPECT_MANIFEST_SHA=")][0].split("=")[1]
        st = f"{fx.root()}/state/m_six"
        sb = lambda: fx.log("sbatch.log")  # noqa: E731
        # (1) walltime vs ITEM_TIMEOUT, every Slurm --time form
        for t, it, ok in (("02:00:00", None, False), ("120", "6900", False), ("1:59:00", "6840", False),
                          ("02:00:00", "3600", True), ("1-00", None, True), ("1-0:30", "60", True), ("90:00", "3600", True)):
            n = len(sb())
            kw = dict(GPU="l40s", TIME=t, **({"ITEM_TIMEOUT": it} if it else {}))
            res = fx.script("submit.sh", "cluster/m_six.txt", "img", "1", **kw)
            need = int(it or 28800) + 300
            if ok:
                check(res[0] == 0 and len(sb()) == n + 1, f"TIME={t} ITEM_TIMEOUT={it or 28800}: submitted", res[1])
            else:
                expect(f"TIME={t} ITEM_TIMEOUT={it or 28800}: refused, naming both numbers", res, 2, "REFUSING", str(need), "s >= TIME")
                check(len(sb()) == n, f"  ... and no sbatch for TIME={t}")
        expect("a malformed TIME is refused", fx.script("submit.sh", "cluster/m_six.txt", "img", "1", GPU="l40s", TIME="1:2:3:4"), 2, "bad TIME")

        def job(sid, **kw):
            for f in ("ran.log", "squeue.log"):
                fx.clear(f)
            shutil.rmtree(st, ignore_errors=True)
            p = subprocess.run(["bash", spool(fx, "job.sh")], env=fx.env(**job_env(fx, sid, 0, EXPECT_MANIFEST_SHA=sha, LIK_END_RETRY_S="0", **kw)),
                               capture_output=True, text=True, timeout=120)
            return p.returncode, p.stdout + p.stderr, [ln.split()[1] for ln in fx.log("ran.log") if ln.startswith("start")]

        # (2) end time: the array master-id task and a per-task-id task both ask squeue for <array>_<task>
        open(fx.S + "/array_master", "w").write("900")
        for sid, task in ((900, 1), (901, 0)):
            rc, out, ran = job(sid, SLURM_ARRAY_JOB_ID="900", SLURM_ARRAY_TASK_ID=str(task))
            asked = [ln.split(" | ")[0] for ln in fx.log("squeue.log") if "%L" in ln]
            check(rc == 0 and sorted(ran) == [f"i{k}" for k in range(1, 7)] and asked == [f"900_{task}"] and "job end:" in out,
                  f"array task _{task} (SLURM_JOB_ID {sid}) reads its own end time via 900_{task} and runs", f"rc={rc} asked={asked}\n{out[-1200:]}")
        rc, out, ran = job(900)    # the old query: the master id alone answers one line per task
        check(rc == 5 and "CANNOT DETERMINE JOB END TIME" in out and "2 line(s)" in out and not ran,
              "the master id without the array form (2 lines) is fatal, rc 5, nothing claimed", f"rc={rc}\n{out[-800:]}")
        os.remove(fx.S + "/array_master")
        open(fx.S + "/squeue_L_empty", "w").close()
        rc, out, ran = job(902, SLURM_ARRAY_JOB_ID="902", SLURM_ARRAY_TASK_ID="0")
        check(rc == 5 and "CANNOT DETERMINE JOB END TIME" in out and not ran, "no answer from squeue is fatal, never 'no limit'", f"rc={rc}\n{out[-800:]}")
        os.remove(fx.S + "/squeue_L_empty")
        shim = f"{fx.root()}/repo/cluster/csail/shim/squeue"
        p = subprocess.run(["bash", shim, "-h", "-j", "1", "-o", "%L"], env={"PATH": "/usr/bin:/bin"}, capture_output=True, text=True)
        check(p.stdout.strip() == "0:00:00", "the in-image shim fails closed without JOB_END_EPOCH (0 s left)", p.stdout + p.stderr)
        # (3) NOTHING CLAIMED: 5 min left, an item needs 90 + 300 s
        open(fx.S + "/timeleft", "w").write("00:05:00\n")
        rc, out, ran = job(903, SLURM_ARRAY_JOB_ID="903", SLURM_ARRAY_TASK_ID="0")
        check(rc == 4 and "NOTHING CLAIMED" in out and "6 remain unclaimed" in out and not ran,
              "a task that claims nothing while items remain exits 4 with the marker", f"rc={rc}\n{out[-1200:]}")
        os.makedirs(f"{fx.root()}/logs", exist_ok=True)
        open(f"{fx.root()}/logs/lik_m_six_1-903_0.out", "w").write(out)
        r = fx.script("poll.sh", fx.c12())
        check(r[0] == 0 and "!! logs/lik_m_six_1-903_0.out:NOTHING CLAIMED" in r[1], "poll.sh flags it", r[1][-1500:])
        # ... while the normal tail (everything done or claimed) stays rc 0 and quiet
        os.remove(fx.S + "/timeleft")
        shutil.rmtree(st, ignore_errors=True)
        os.makedirs(st)
        for k in range(1, 7):
            open(f"{st}/i{k}.done", "w").close()
        p = subprocess.run(["bash", spool(fx, "job.sh")], env=fx.env(**job_env(fx, 904, 0, EXPECT_MANIFEST_SHA=sha)),
                           capture_output=True, text=True, timeout=120)
        o = p.stdout + p.stderr
        check(p.returncode == 0 and "NOTHING CLAIMED" not in o, "an array's empty tail exits 0, quietly", o[-800:])
    finally:
        fx.close()


def t_blackhole():
    """A GPU fault adds the node to the task's OWN array's ExcNodeList (OBST 3212436 drained 46 of 48 tasks onto
    torralba-3090-3 in a minute), never twice, fail-safe when scontrol refuses, and not at all outside an array."""
    fx = Fx()
    try:
        r = staged(fx)
        sha = [ln for ln in r[1].splitlines() if ln.startswith("EXPECT_MANIFEST_SHA=")][0].split("=")[1]
        open(fx.S + "/gpu_broken", "w").close()
        hn = f"{fx.bin}/hostname"
        open(hn, "w").write('#!/bin/bash\n[ "$1" = -s ] && echo node-x || echo node-x.csail.mit.edu\n')
        os.chmod(hn, 0o755)
        bad = f"{fx.CSR}/bad_nodes.log"
        exc = fx.S + "/excnodes"

        def job(sid, **kw):
            fx.clear("scontrol.log")
            p = subprocess.run(["bash", spool(fx, "job.sh")], env=fx.env(**job_env(fx, sid, 0, EXPECT_MANIFEST_SHA=sha, **kw)),
                               capture_output=True, text=True, timeout=120)
            return p.returncode, p.stdout + p.stderr, [ln for ln in fx.log("scontrol.log") if ln.startswith("scontrol update")]

        arr = dict(SLURM_ARRAY_JOB_ID="950", SLURM_ARRAY_TASK_ID="1")
        open(exc, "w").write("improbablex001,torralba-3090-1\n")
        rc, out, upd = job(951, **arr)
        check(rc == 3 and "GPU FAULT" in out and "excluded node-x from array 950" in out
              and upd == ["scontrol update JobId=950 ExcNodeList=improbablex001,torralba-3090-1,node-x"]
              and open(exc).read().strip() == "improbablex001,torralba-3090-1,node-x",
              "a GPU fault appends its node to its own array's ExcNodeList and exits 3", f"rc={rc} upd={upd}\n{out[-1000:]}")
        check(open(bad).read().splitlines()[-1].split()[1] == "node-x", "... and still records the node in bad_nodes.log")
        check(not fx.log("ran.log"), "... and runs no item")
        rc, out, upd = job(952, **dict(arr, SLURM_ARRAY_TASK_ID="2"))
        check(rc == 3 and "already excludes node-x" in out and not upd, "a second fault on the same node updates nothing", out[-800:])
        os.remove(exc)
        open(fx.S + "/scontrol_update_fail", "w").close()
        n = len(open(bad).read().splitlines())
        rc, out, upd = job(953, **dict(arr, SLURM_ARRAY_TASK_ID="3"))
        check(rc == 3 and upd == ["scontrol update JobId=950 ExcNodeList=node-x"] and "returned nonzero (logged only" in out
              and len(open(bad).read().splitlines()) == n + 1,
              "a refused update is only logged: exit 3, bad_nodes.log appended", f"rc={rc} upd={upd}\n{out[-800:]}")
        os.remove(fx.S + "/scontrol_update_fail")
        rc, out, upd = job(954)
        check(rc == 3 and "not an array job" in out and not upd, "outside an array no ExcNodeList update is tried", out[-800:])
        rc, out, upd = job(955, **dict(arr, SLURMD_NODENAME="gpu19-1.drl"))
        check(rc == 3 and upd == ["scontrol update JobId=950 ExcNodeList=gpu19-1.drl"] and open(bad).read().splitlines()[-1].split()[1] == "gpu19-1.drl",
              "a faulty node is recorded under Slurm's name for it, which may hold a dot", f"rc={rc} upd={upd}\n{out[-800:]}")
        # a follow-on array chained to the one it continues: DEPENDENCY passes through to sbatch, validated
        sb = lambda: fx.log("sbatch.log")  # noqa: E731
        r = fx.script("submit.sh", "cluster/m_six.txt", "img", "4", GPU="l40s", MAX_RUNNING="2", DEPENDENCY="afterany:3212436")
        check(r[0] == 0 and "--array=0-3%2 --dependency=afterany:3212436" in sb()[-1] and "--dependency=afterany:3212436" in r[1],
              "DEPENDENCY=afterany:<id> reaches sbatch and the PLAN line", r[1][-600:] + (sb() or [""])[-1])
        n = len(sb())
        for badd in ("afterany:abc", "afterany", "afterany:1;rm", "--wrap=x"):
            expect(f"DEPENDENCY={badd!r} is refused", fx.script("submit.sh", "cluster/m_six.txt", "img", "1", GPU="l40s", DEPENDENCY=badd),
                   2, "bad DEPENDENCY")
        check(len(sb()) == n, "... with no sbatch call")
        r = fx.script("submit.sh", "cluster/m_six.txt", "img", "1", GPU="l40s")
        check(r[0] == 0 and "--dependency" not in sb()[-1], "no DEPENDENCY, no --dependency", sb()[-1])
    finally:
        fx.close()


GROUPS = {"fast": [t_stage, t_submit, t_job, t_preempt, t_collect, t_flow, t_fits, t_dry_runs, t_build_submit, t_guards, t_blackhole]}


def main():
    _tiers.run(GROUPS)
    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
