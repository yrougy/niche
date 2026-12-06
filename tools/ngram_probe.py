#!/usr/bin/env python3
"""ngram_probe.py — phase-attributed I/O + fault probe for llama-server runs.

Starts a llama-server, samples /proc counters around labelled /completion requests,
and writes a summary with per-window major/minor faults, process read_bytes, and
per-disk sector reads (SSD vs HDD). Usage:

  python3 tools/ngram_probe.py --name q4-static --model <shard1.gguf> \
      --flags "-ngl 99 -cmoe --moe-cache-mib 4864 ..." --pp-n 2048 --tg-n 256

Outputs /tmp/ngram-probe/<name>/{samples.csv,summary.txt,server.log,requests.json}
"""
import argparse, csv, json, os, signal, subprocess, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
LLAMA = os.path.join(os.path.dirname(HERE), "llama.cpp")
BIN = os.path.join(LLAMA, "build", "bin", "llama-server")
PORT_DEFAULT = 8012


def read_stat(pid):
    with open(f"/proc/{pid}/stat") as f:
        parts = f.read().split()
    i = next(k for k, x in enumerate(parts) if x.endswith(")"))
    f = parts[i + 1:]
    return int(f[7]), int(f[9])  # minflt (field 10), majflt (field 12)


def read_io(pid):
    kv = {}
    try:
        with open(f"/proc/{pid}/io") as f:
            for line in f:
                k, _, v = line.partition(":")
                kv[k.strip()] = int(v.strip() or 0)
    except FileNotFoundError:
        pass
    return kv.get("read_bytes", 0), kv.get("write_bytes", 0)


def read_memavailable():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    return 0


def read_diskstats():
    """sectors read per block device (field 6, 512-byte sectors)."""
    res = {}
    with open("/proc/diskstats") as f:
        for line in f:
            p = line.split()
            if len(p) > 5 and not p[2].startswith(("loop", "ram")):
                res[p[2]] = int(p[5]) * 512
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--flags", default="")
    ap.add_argument("--pp-n", type=int, default=2048)
    ap.add_argument("--tg-n", type=int, default=256)
    ap.add_argument("--port", type=int, default=PORT_DEFAULT)
    ap.add_argument("--keep", action="store_true", help="keep the server running after the probe")
    ap.add_argument("--pp-file", help="file whose contents (repeated to --pp-n tokens) form the pp prompt")
    ap.add_argument("--tg-prompt", default="The capital of France is")
    args = ap.parse_args()

    outdir = f"/tmp/ngram-probe/{args.name}"
    os.makedirs(outdir, exist_ok=True)
    port = args.port

    # prompt texts
    sent = "The quick brown fox jumps over the lazy dog. "
    if args.pp_file:
        base = open(args.pp_file).read()
        reps = max(1, args.pp_n * 5 // max(1, len(base)))
        long_prompt = base * reps
    else:
        long_prompt = sent * max(1, args.pp_n // 9)
    tg_prompt = args.tg_prompt

    cmd = [BIN, "-m", args.model] + args.flags.split() + [
        "--host", "127.0.0.1", "--port", str(port),
        "-c", "8192", "-fa", "on", "--cache-type-k", "q4_0", "--cache-type-v", "q4_0",
        "-ub", "512", "-t", "8", "--threads-batch", "8", "--parallel", "1",
        "--temp", "0", "-s", "42", "--no-webui",
        "--moe-stats", f"{outdir}/stats.csv",
    ]
    print("cmd:", " ".join(cmd), flush=True)
    log = open(f"{outdir}/server.log", "w")
    srv = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, cwd=LLAMA)
    pid = srv.pid

    # wait for health
    import urllib.request
    t_ready = None
    for _ in range(600):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
            t_ready = time.time()
            break
        except Exception:
            if srv.poll() is not None:
                print("server died at startup, see", f"{outdir}/server.log")
                sys.exit(1)
            time.sleep(2)
    if t_ready is None:
        print("server not ready in 20 min")
        srv.kill()
        sys.exit(1)
    print(f"server ready (pid {pid}) after {t_ready - time.time() + (time.time() - t_ready):.0f}s", flush=True)

    stop = threading.Event()
    samples = []

    def sampler():
        while not stop.is_set():
            try:
                mn, mj = read_stat(pid)
                rb, wb = read_io(pid)
                ma = read_memavailable()
                ds = read_diskstats()
                samples.append((time.time(), mn, mj, rb, wb, ma, ds.get("sdb", 0), ds.get("sda", 0)))
            except FileNotFoundError:
                break
            stop.wait(0.1)

    th = threading.Thread(target=sampler, daemon=True)
    th.start()

    requests = []

    def request(label, prompt, max_tokens):
        body = json.dumps({"prompt": prompt, "max_tokens": max_tokens, "temperature": 0, "stream": False}).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{port}/completion", data=body,
                                     headers={"Content-Type": "application/json"})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=1800) as r:
            d = json.load(r)
        t1 = time.time()
        requests.append({"label": label, "t0": t0, "t1": t1, "timings": d.get("timings", {})})
        t = d.get("timings", {})
        print(f"[{label}] prompt_n={t.get('prompt_n')} pp={t.get('prompt_per_second', 0):.1f} "
              f"predicted_n={t.get('predicted_n')} tg={t.get('predicted_per_second', 0):.2f} "
              f"wall={t1 - t0:.1f}s", flush=True)

    try:
        request("warmup", "Hello.", 16)
        request("pp", long_prompt, 8)
        request("tg", tg_prompt, args.tg_n)
        request("tg2", tg_prompt, args.tg_n)  # warm repeat: engram pages + MoE cache now resident
    finally:
        stop.set()
        th.join(timeout=2)
        if not args.keep:
            srv.send_signal(signal.SIGINT)
            try:
                srv.wait(timeout=60)
            except subprocess.TimeoutExpired:
                srv.kill()
        log.close()

    with open(f"{outdir}/samples.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "minflt", "majflt", "read_bytes", "write_bytes", "mem_avail", "sdb_read", "sda_read"])
        w.writerows(samples)
    with open(f"{outdir}/requests.json", "w") as f:
        json.dump(requests, f, indent=1)

    # per-window summary
    lines = [f"name={args.name} model={args.model}"]
    for r in requests:
        win = [s for s in samples if r["t0"] <= s[0] <= r["t1"]]
        if not win:
            continue
        a, b = win[0], win[-1]
        t = r["timings"]
        lines.append(
            f"{r['label']}: wall={r['t1'] - r['t0']:.2f}s "
            f"prompt_n={t.get('prompt_n', '?')} pp={t.get('prompt_per_second', 0):.1f} "
            f"predicted_n={t.get('predicted_n', '?')} tg={t.get('predicted_per_second', 0):.2f} | "
            f"minflt={b[1] - a[1]} majflt={b[2] - a[2]} "
            f"read_bytes={(b[3] - a[3]) / 1e6:.1f}MiB "
            f"sdb={(b[6] - a[6]) / 1e6:.1f}MiB sda={(b[7] - a[7]) / 1e6:.1f}MiB "
            f"memavail_min={min(s[5] for s in win) / 2**30:.2f}GiB")
    load_win = [s for s in samples if s[0] < requests[0]["t0"]]
    if load_win:
        a, b = load_win[0], load_win[-1]
        lines.append(f"load+warmup window: minflt={b[1] - a[1]} majflt={b[2] - a[2]} "
                     f"read_bytes={(b[3] - a[3]) / 2**20:.1f}MiB sdb={(b[6] - a[6]) / 2**20:.1f}MiB "
                     f"sda={(b[7] - a[7]) / 2**20:.1f}MiB ready_t={t_ready:.0f}")
    summary = "\n".join(lines)
    print(summary, flush=True)
    with open(f"{outdir}/summary.txt", "w") as f:
        f.write(summary + "\n")


if __name__ == "__main__":
    main()