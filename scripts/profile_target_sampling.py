"""Profile a benchmark driver's TARGET SAMPLING under cProfile (the mobile sampler fix, step (a)).

    python scripts/profile_target_sampling.py TAG DRIVER [driver args ...]

Runs DRIVER (normally with `--prepare-only`) in this process under cProfile and writes
results/sampler_profile/benchmark/TAG/profile.txt (under the repo, where run_items.sh publishes
an item whose id is TAG): the top functions by own time and by cumulative time, then the calls that
matter to the sampler (collision eval, configuration-to-plant map, containment pose and test,
the mug screen, the draw itself) with their call counts and seconds. A SIGTERM (run_items.sh's
item timeout) still writes the report, from whatever ran. Measurement only: nothing here is used
by a benchmark.
"""
import cProfile
import io
import os
import pstats
import runpy
import signal
import sys

KEYS = ("Eval", "ConfigToPlantQ", "GridToPlantQ", "_mobile_map", "ContainmentPose", "pose",
        "PointInShelfCompartments", "Penetrates", "Draw", "SampleShelfTargets", "Assemble",
        "SetPositions", "CalcPose")


def report(prof, path):
    out = io.StringIO()
    st = pstats.Stats(prof, stream=out)
    st.sort_stats("tottime").print_stats(40)
    st.sort_stats("cumulative").print_stats(60)
    out.write("\n== sampler calls (ncalls, tottime, cumtime) ==\n")
    total = max(st.total_tt, 1e-9)
    out.write(f"(total {total:.1f} s; calls above 0.5% of it)\n")
    for (f, line, name), (cc, nc, tt, ct, _) in sorted(st.stats.items(), key=lambda kv: -kv[1][3]):
        if any(k in name for k in KEYS) and ct > 0.005 * total:
            out.write(f"{nc:>10d} {tt:10.2f} {ct:10.2f}  {name}  ({os.path.basename(f)}:{line})\n")
    with open(path, "w") as fh:
        fh.write(out.getvalue())


def main():
    tag, driver, *args = sys.argv[1:]
    repo = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
    out_dir = os.path.join(repo, "results", "sampler_profile", "benchmark", tag)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "profile.txt")
    prof = cProfile.Profile()

    def on_term(signum, frame):
        prof.disable()
        report(prof, path)
        os._exit(124)

    signal.signal(signal.SIGTERM, on_term)
    sys.argv = [driver] + args
    prof.enable()
    try:
        runpy.run_path(driver, run_name="__main__")
    except SystemExit:
        pass
    finally:
        prof.disable()
        report(prof, path)


if __name__ == "__main__":
    main()
