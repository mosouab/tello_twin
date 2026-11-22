"""Record the builder's test fixture (spec 11.1: "the builder on a small recorded fake bag stored as a test
fixture"). Not a test; run it by hand, from the repository root, after `colcon build`:

    scripts/in_jazzy.sh "python3 src/tello_dataset/test/make_fixture.py"

It flies ident_short on the fake backend (session and flight launches, on a private local-only ROS domain) into a
temporary dataset root, then writes test/data/fixture/raw/fixture/:
  - session.yaml and fixture_01_ident_short/flight.yaml, with absolute paths made repository-relative;
  - fixture_01_ident_short/bag/flight.mcap: the bag reduced to the topics the builder reads, zstd-compressed.
"""
from __future__ import annotations

import os
import random
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import yaml
from mcap.reader import make_reader
from mcap.writer import CompressionType, Writer

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
SESSION, PLAN = "fixture", "ident_short"
DEST = HERE / "data" / "fixture" / "raw" / SESSION
sys.path.insert(0, str(REPO / "src" / "tello_dataset"))
from tello_dataset.bag import TOPICS  # noqa: E402


def trim(bag_dir: Path, dst: Path, topics: list[str]) -> int:
    """Copy the messages of `topics` from every MCAP file in bag_dir into one zstd-compressed MCAP file."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(dst, "wb") as out:
        w = Writer(out, compression=CompressionType.ZSTD)
        w.start(profile="ros2", library="tello_dataset make_fixture")
        schemas, channels = {}, {}
        for src in sorted(bag_dir.glob("*.mcap")):
            with open(src, "rb") as f:
                for schema, channel, message in make_reader(f).iter_messages(topics=topics, log_time_order=True):
                    skey, ckey = (src, schema.id), (src, channel.id)
                    if skey not in schemas:
                        schemas[skey] = w.register_schema(schema.name, schema.encoding, schema.data)
                    if ckey not in channels:
                        channels[ckey] = w.register_channel(channel.topic, channel.message_encoding,
                                                            schemas[skey], channel.metadata)
                    w.add_message(channels[ckey], message.log_time, message.data, message.publish_time,
                                  message.sequence)
                    n += 1
        w.finish()
    return n


def relative(path: str) -> str:
    try:
        return str(Path(path).resolve().relative_to(REPO))
    except ValueError:
        return Path(path).name


def main() -> int:
    env = dict(os.environ, ROS_DOMAIN_ID=str(random.randint(1, 101)), ROS_AUTOMATIC_DISCOVERY_RANGE="LOCALHOST")
    root = Path(tempfile.mkdtemp(prefix="tello_fixture_"))
    common = [f"session:={SESSION}", "backend:=fake", f"dataset_root:={root}"]
    session = subprocess.Popen(["ros2", "launch", "tello_bringup", "session.launch.py", "console:=none", *common],
                               env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        time.sleep(3.0)
        plan = REPO / "src" / "tello_flight" / "plans" / f"{PLAN}.yaml"
        subprocess.run(["ros2", "launch", "tello_bringup", "flight.launch.py", f"plan:={plan}", *common], env=env,
                       stdout=subprocess.DEVNULL, check=True, timeout=180)
    finally:
        session.send_signal(signal.SIGINT)
        session.wait(timeout=30)
    src = root / "fake" / "raw" / SESSION / f"{SESSION}_01_{PLAN}"
    flight = yaml.safe_load((src / "flight.yaml").read_text())
    if flight.get("result") != "completed":
        print(f"flight did not complete: {flight.get('result')}", file=sys.stderr)
        return 1
    flight["plan"]["path"] = relative(flight["plan"]["path"])
    session_rec = yaml.safe_load((src.parent / "session.yaml").read_text())
    session_rec["lab_file"] = relative(session_rec["lab_file"])
    shutil.rmtree(DEST, ignore_errors=True)
    dst = DEST / src.name
    (dst / "bag").mkdir(parents=True)
    (DEST / "session.yaml").write_text(yaml.safe_dump(session_rec, sort_keys=False))
    (dst / "flight.yaml").write_text(yaml.safe_dump(flight, sort_keys=False))
    n = trim(src / "bag", dst / "bag" / "flight.mcap", [flight["vicon"]["topic"], *TOPICS])
    size = (dst / "bag" / "flight.mcap").stat().st_size
    print(f"fixture: {n} messages, {size / 1e6:.2f} MB in {dst}")
    shutil.rmtree(root, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
