#!/usr/bin/env python3
"""Live 1s-refresh monitor for Colab VMs, `work`, `cloud`, and `cloud2` (pw-style).

Reads `colab_pool_status.json` and `tpu_v6e1_status.json` every 1s for live VM
slots, tiers, states, plain-English Task descriptions, Tool names (`AF3`,
`AF3H MCMC`, `OpenMM MD`), estimated ETAs, queue counts, CU balance, and TPU
v6e-1 status. In parallel, polls live Colab VM GPU%/VRAM% via `colab exec` and
remote compute servers (`work`, `cloud`, and `cloud2`) via headless
`ssh -o BatchMode=yes` every ~4s in background threads so the 1s UI refresh
never blocks and local login-node CPU stays near 0%.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from typing import Any, Callable


REPO_ROOT = Path(__file__).resolve().parent.parent
HUB_ROOT = REPO_ROOT
DEFAULT_POOL_STATUS = HUB_ROOT / "glyco_binders" / "logs" / "colab_pool_status.json"
DEFAULT_TPU_STATUS = HUB_ROOT / "glyco_binders" / "logs" / "tpu_v6e1_status.json"
DEFAULT_COLAB_CONFIG = Path.home() / ".config" / "colab-cli" / "sessions.json"
DEFAULT_FLEET_CONFIG = Path.home() / ".gemini" / "skills" / "it-ops" / "config" / "fleet_config.json"
DEFAULT_SHARED_GPU_QUEUE = Path.home() / ".gemini" / "state" / "gpu_queue"
_NON_PROJECT_DIRS = frozenset({"scripts", "logs", "docs", "md_runs", "runs", "deliverables"})

REMOTE_NVSMI_PY = (
    "import glob, json, os, re, subprocess\n"
    "out = subprocess.check_output("
    "['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total', '--format=csv,noheader,nounits'],"
    "text=True, timeout=5)\n"
    "print('__NVSMI__=' + out.strip().splitlines()[0])\n"
    "try:\n"
    "    meta = {}\n"
    "    qs_path = '/content/queue_status.json'\n"
    "    if os.path.isfile(qs_path):\n"
    "        qs = json.load(open(qs_path, encoding='utf-8'))\n"
    "        cj = qs.get('current_job')\n"
    "        jobs = qs.get('jobs') or {}\n"
    "        if cj:\n"
    "            meta['job_id'] = str(cj)\n"
    "            jinfo = jobs.get(cj) or {}\n"
    "            if jinfo.get('t_start'):\n"
    "                meta['started_utc'] = str(jinfo['t_start'])\n"
    "        elif qs.get('finished_utc'):\n"
    "            meta['vm_state'] = 'IDLE'\n"
    "        if jobs:\n"
    "            meta['done_jobs'] = sum(\n"
    "                1 for v in jobs.values() if isinstance(v, dict) and v.get('state') in ('done', 'already_done')\n"
    "            )\n"
    "    if os.path.isdir('/content/mtgase'):\n"
    "        meta['project'] = 'mTGase'\n"
    "    for p in glob.glob('/proc/[0-9]*/cmdline'):\n"
    "        try:\n"
    "            raw = open(p, 'rb').read().replace(b'\\x00', b' ').decode('utf-8', 'ignore')\n"
    "        except Exception:\n"
    "            continue\n"
    "        if 'run_colab_md_queue.py' in raw:\n"
    "            m_mf = re.search(r'--manifest\\s+(\\S+)', raw)\n"
    "            if m_mf:\n"
    "                mf_path = m_mf.group(1)\n"
    "                meta['manifest'] = os.path.basename(mf_path)\n"
    "                try:\n"
    "                    mf_obj = json.load(open(mf_path, encoding='utf-8'))\n"
    "                    if isinstance(mf_obj, list):\n"
    "                        meta['total_jobs'] = len(mf_obj)\n"
    "                except Exception:\n"
    "                    pass\n"
    "        if 'run_gate0_md.py' in raw or 'run_one_md.py' in raw or 'openmm' in raw.lower():\n"
    "            meta.setdefault('job_type', 'md')\n"
    "            m_ns = re.search(r'--prod-ns\\s+([0-9.]+)', raw)\n"
    "            if m_ns:\n"
    "                meta['duration_ns'] = float(m_ns.group(1))\n"
    "            if 'job_id' not in meta:\n"
    "                m_out = re.search(r'--out-dir\\s+(\\S+)', raw)\n"
    "                if m_out:\n"
    "                    meta['job_id'] = os.path.basename(m_out.group(1).rstrip('/'))\n"
    "        elif 'run_alphafold' in raw or 'colab_af3' in raw:\n"
    "            meta.setdefault('job_type', 'af3h' if 'af3h' in raw.lower() else 'af3_validate')\n"
    "        elif 'rfd4' in raw.lower():\n"
    "            meta.setdefault('job_type', 'rfd4')\n"
    "    if meta:\n"
    "        print('__META__=' + json.dumps(meta, separators=(',', ':')))\n"
    "except Exception:\n"
    "    pass\n"
)

# Python 3.8+ compatible remote host probe (work runs Python 3.8, cloud runs 3.12).
REMOTE_HOST_PROBE_PY = r"""
import glob
import json
import os
import pwd
import re
import shutil
import subprocess

def run_cmd(cmd, timeout=3):
    try:
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout, check=False)
        return res.returncode, res.stdout or ""
    except Exception:
        return 1, ""

def fnum(val):
    try:
        v = float(str(val).strip())
        return v
    except Exception:
        return None

gpus = []
gpu_idx_by_uuid = {}
gpu_error = ""
rc, gpu_out = run_cmd([
    "nvidia-smi",
    "--query-gpu=index,uuid,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
    "--format=csv,noheader,nounits",
], timeout=4)
if rc == 0:
    for line in gpu_out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            continue
        try:
            idx = int(parts[0])
        except Exception:
            continue
        uuid = parts[1]
        gpu_idx_by_uuid[uuid] = idx
        gpus.append({
            "index": idx,
            "uuid": uuid,
            "name": parts[2],
            "util_pct": fnum(parts[3]),
            "mem_used_mib": fnum(parts[4]),
            "mem_total_mib": fnum(parts[5]),
            "temp_c": fnum(parts[6]) if len(parts) > 6 else None,
            "power_w": fnum(parts[7]) if len(parts) > 7 else None,
        })
if not gpus:
    err_txt = (gpu_out or "").strip()
    if "mismatch" in err_txt.lower():
        gpu_error = "NVML driver/lib mismatch (reboot needed after jobs finish)"
    elif err_txt:
        gpu_error = err_txt.splitlines()[0][:64]
    elif rc != 0:
        gpu_error = "nvidia-smi failed (rc=%d)" % rc
    for info_path in sorted(glob.glob("/proc/driver/nvidia/gpus/*/information")):
        try:
            txt = open(info_path, "r", encoding="utf-8").read()
            m_idx = re.search(r"Device Minor:\s*(\d+)", txt)
            m_mod = re.search(r"Model:\s*(.+)", txt)
            m_uuid = re.search(r"GPU UUID:\s*(\S+)", txt)
            if m_idx:
                idx = int(m_idx.group(1))
                uuid = m_uuid.group(1).strip() if m_uuid else ""
                gpus.append({
                    "index": idx,
                    "uuid": uuid,
                    "name": m_mod.group(1).strip() if m_mod else "NVIDIA GPU",
                    "util_pct": None,
                    "mem_used_mib": None,
                    "mem_total_mib": None,
                    "temp_c": None,
                    "power_w": None,
                })
        except Exception:
            pass
    gpus.sort(key=lambda g: g["index"])

gpu_apps = {}
rc, apps_out = run_cmd([
    "nvidia-smi",
    "--query-compute-apps=pid,gpu_uuid,used_memory",
    "--format=csv,noheader,nounits",
], timeout=4)
if rc == 0:
    for line in apps_out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            pid = int(parts[0])
        except Exception:
            continue
        uuid = parts[1]
        used_mib = fnum(parts[2])
        gpu_apps[pid] = {
            "gpu_index": gpu_idx_by_uuid.get(uuid),
            "used_mib": used_mib,
        }

load1 = None
try:
    with open("/proc/loadavg", "r", encoding="utf-8") as fh:
        load1 = float(fh.read().split()[0])
except Exception:
    pass
ncpu = os.cpu_count()

disk_avail_gb = None
disk_total_gb = None
disk_used_pct = None
disk_path = "/data" if os.path.exists("/data") else "/"
try:
    du = shutil.disk_usage(disk_path)
    disk_avail_gb = du.free / (1024.0 ** 3)
    disk_total_gb = du.total / (1024.0 ** 3)
    disk_used_pct = int(round((du.used * 100.0 / du.total))) if du.total > 0 else 0
except Exception:
    pass

try:
    current_user = os.environ.get("USER") or pwd.getpwuid(os.getuid()).pw_name
except Exception:
    current_user = str(os.getuid())

ps_rows = []
own_pids = set()
rc, ps_out = run_cmd(["ps", "-u", current_user, "-o", "pid=,ppid=,etime=,%cpu=,args="], timeout=3)
if rc == 0:
    for line in ps_out.splitlines():
        m = re.match(r"^\s*(\d+)\s+(\d+)\s+(\S+)\s+([0-9.]+)\s+(.*)$", line)
        if not m:
            continue
        pid = int(m.group(1))
        ppid = int(m.group(2))
        etime = m.group(3)
        cpu = float(m.group(4))
        args = m.group(5)
        own_pids.add(pid)
        ps_rows.append({
            "pid": pid,
            "ppid": ppid,
            "etime": etime,
            "cpu_pct": cpu,
            "args": args,
        })

foreign_pids = [str(p) for p in sorted(gpu_apps.keys()) if p not in own_pids]
foreign_rows = []
if foreign_pids:
    rc, fps_out = run_cmd(["ps", "-o", "pid=,user=,etime=,%cpu=,comm=", "-p", ",".join(foreign_pids)], timeout=3)
    if rc == 0:
        for line in fps_out.splitlines():
            m = re.match(r"^\s*(\d+)\s+(\S+)\s+(\S+)\s+([0-9.]+)\s+(.*)$", line)
            if not m:
                continue
            pid = int(m.group(1))
            app = gpu_apps.get(pid, {})
            foreign_rows.append({
                "pid": pid,
                "user": m.group(2),
                "etime": m.group(3),
                "cpu_pct": float(m.group(4)),
                "comm": m.group(5).strip(),
                "gpu_index": app.get("gpu_index"),
                "used_mib": app.get("used_mib"),
            })

work_queue = None
if globals().get("PROBE_GLYCO_WQ", False):
    wq_path = "<DATA_ROOT>/protein-design/glyco_binders/logs/work_queue_status.json"
    if os.path.isfile(wq_path):
        try:
            with open(wq_path, "r", encoding="utf-8") as fh:
                wq_raw = json.load(fh)
            if isinstance(wq_raw, dict):
                qc = wq_raw.get("queue_counts") or {}
                cj = wq_raw.get("current_job") or {}
                work_queue = {
                    "state": wq_raw.get("state"),
                    "pid": wq_raw.get("pid"),
                    "running": qc.get("running", 0),
                    "pending": qc.get("pending", 0),
                    "done": qc.get("done", 0),
                    "failed": qc.get("failed", 0),
                    "current_job_id": cj.get("job_id") if isinstance(cj, dict) else None,
                    "next_pending_job_id": wq_raw.get("next_pending_job_id"),
                }
        except Exception:
            pass

manifest = {}
manifest_path = "<DATA_ROOT>/protein-design/md_runs/manifest.json"
if os.path.isfile(manifest_path):
    try:
        with open(manifest_path, "r", encoding="utf-8") as fh:
            m_raw = json.load(fh)
        if isinstance(m_raw, dict):
            manifest = m_raw
    except Exception:
        pass

def read_mtgase_queue_dir(q_root):
    if not os.path.isdir(q_root):
        return None
    sub = {}
    for k in ("running", "pending", "done", "failed"):
        d = os.path.join(q_root, k)
        try:
            sub[k] = [f for f in os.listdir(d) if f.endswith(".json") and not f.startswith(".")] if os.path.isdir(d) else []
        except Exception:
            sub[k] = []

    def _safe_load(path):
        try:
            with open(path, "r", encoding="utf-8") as fh:
                obj = json.load(fh)
            return obj if isinstance(obj, dict) else {}
        except Exception:
            return {}

    running_items = []
    for fname in sorted(sub["running"]):
        fpath = os.path.join(q_root, "running", fname)
        d = _safe_load(fpath)
        jid = str(d.get("job_id") or fname[:-5])
        running_items.append({
            "job_id": jid,
            "human_label": d.get("human_label"),
            "tool_label": d.get("tool_label"),
            "gpu_ids": d.get("gpu_ids") or [],
            "progress_pct": d.get("progress_pct"),
            "eta_secs": d.get("eta_secs"),
            "eta_mins": d.get("eta_mins"),
            "started_at": d.get("started_at"),
            "started_epoch": d.get("started_epoch"),
        })

    pending_raw = []
    for fname in sorted(sub["pending"]):
        fpath = os.path.join(q_root, "pending", fname)
        d = _safe_load(fpath)
        try:
            prio = int(d.get("priority", 0))
        except Exception:
            prio = 0
        try:
            mt = os.path.getmtime(fpath)
        except Exception:
            mt = 0.0
        pending_raw.append(((-prio, mt, fname), d, fname))
    pending_raw.sort(key=lambda x: x[0])

    pending_items = []
    for _, d, fname in pending_raw[:8]:
        try:
            prio = int(d.get("priority", 0))
        except Exception:
            prio = 0
        try:
            gpus_req = int(d.get("gpus", 1))
        except Exception:
            gpus_req = 1
        pending_items.append({
            "job_id": str(d.get("job_id") or fname[:-5]),
            "human_label": d.get("human_label"),
            "tool_label": d.get("tool_label"),
            "priority": prio,
            "gpus": gpus_req,
        })

    return {
        "queue_dir": q_root,
        "running_count": len(sub["running"]),
        "pending_count": len(sub["pending"]),
        "done_count": len(sub["done"]),
        "failed_count": len(sub["failed"]),
        "running": running_items,
        "pending": pending_items,
    }

mtgase_queue = read_mtgase_queue_dir("<DATA_ROOT>/mTGase/queue") if globals().get("PROBE_MTGASE_Q", False) else None

def extract_peptide_tag_chains(rows):
    chains = []
    for row in rows:
        args = row.get("args") or ""
        if "peptide_tag" not in args:
            continue
        low = args.lower()
        wait_pid = None
        script_name = None
        if "while kill -0 " in low:
            m_after = re.search(r"done;\s*(.+)$", args)
            if not m_after:
                continue
            after = m_after.group(1)
            m_sub = re.search(r"([A-Za-z0-9_.-]+\.(?:py|sh))", after)
            if not m_sub:
                continue
            script_name = m_sub.group(1)
            m_wk = re.search(r"while\s+kill\s+-0\s+(\d+)", args)
            if m_wk:
                wait_pid = int(m_wk.group(1))
        elif "handoff" in low:
            m_py = re.search(r"([A-Za-z0-9_.-]+\.(?:py|sh))", args)
            if not m_py:
                continue
            script_name = m_py.group(1)
            m_ho = re.search(r"handoff\S*\.sh\s+(\d+)", args)
            if m_ho:
                wait_pid = int(m_ho.group(1))
        else:
            continue
        cids_m = re.search(r"--(?:cids|names)\s+([^\s]+(?:\s+[^-\s][^\s]*)*)", args)
        extra = ""
        if cids_m:
            val = re.sub(r"\s+--.*$", "", cids_m.group(1)).strip()
            if val:
                extra = " (" + val + ")"
        chains.append({
            "pid": row["pid"],
            "etime": row["etime"],
            "wait_pid": wait_pid,
            "label": script_name + extra,
        })
    return chains

peptide_tag_chains = extract_peptide_tag_chains(ps_rows) if globals().get("PROBE_PEPTIDE_TAG_Q", False) else []

PIPE_RE = re.compile(
    r"(run_one_md\.py|colab_md_worker|run_colab_stage_md\.py|run_work_queue\.py|run_af3|run_alphafold|"
    r"rfd4|mpnn|openmm|reglyco_score|autolaunch_n624|run_n624|score_v|filter_v|"
    r"live_cif2pse|tmol|uv pip install|mamba create|"
    r"mtgase_gpu_runner|build_thioester_params|run_gate0_af3_controls|prep_gate0_complexes)"
)
IGNORE_RE = re.compile(r"(sshd:|/bin/ps\b|\bps -u\b|pd_watch\.sh|colab_watch|nvidia-smi|\bsleep\b)")

# Identify bash -c wrapper parents whose children are tracked GPU/pipeline jobs
child_by_ppid = {}
for row in ps_rows:
    child_by_ppid.setdefault(row["ppid"], []).append(row)

def extract_md_metrics(job_id, args):
    out_dir = None
    if job_id and job_id in manifest and isinstance(manifest[job_id], dict):
        rel = manifest[job_id].get("rel_out")
        if rel:
            out_dir = os.path.join("<DATA_ROOT>/protein-design", rel)
    if not out_dir:
        m = re.search(r"out_dir=(?:pathlib\.)?Path\(['\"]([^'\"]+)['\"]\)", args)
        if m:
            out_dir = m.group(1)
    if not out_dir or not os.path.isdir(out_dir):
        return None
    cands = glob.glob(os.path.join(out_dir, "*", "*_metrics_live.json")) + glob.glob(
        os.path.join(out_dir, "*_metrics_live.json")
    )
    best = None
    best_mt = -1.0
    for p in cands:
        try:
            mt = os.path.getmtime(p)
            if mt > best_mt:
                best_mt = mt
                best = p
        except Exception:
            pass
    if not best:
        return None
    try:
        with open(best, "r", encoding="utf-8") as fh:
            d = json.load(fh)
        return {
            "sim_time_ns": d.get("sim_time_ns"),
            "target_ns": d.get("target_ns"),
            "ns_per_day": d.get("ns_per_day"),
            "platform": d.get("platform"),
            "updated_utc": d.get("updated_utc"),
        }
    except Exception:
        return None

def infer_gpu_index_from_proc(pid):
    try:
        raw = open("/proc/%d/environ" % pid, "rb").read()
        for entry in raw.split(b"\x00"):
            if entry.startswith(b"CUDA_VISIBLE_DEVICES="):
                val = entry.split(b"=", 1)[1].decode("utf-8", "ignore").strip()
                first = val.split(",")[0].strip()
                if first.isdigit():
                    return int(first)
    except Exception:
        pass
    return None

jobs = []
for row in ps_rows:
    pid = row["pid"]
    args = row["args"]
    is_gpu = pid in gpu_apps
    if IGNORE_RE.search(args) and not is_gpu:
        continue
    if not is_gpu and not PIPE_RE.search(args):
        continue
    # Skip bash -c wrapper if it spawned a tracked child process
    if not is_gpu and args.lstrip().startswith(("bash -c", "/bin/bash -c", "sh -c")):
        kids = child_by_ppid.get(pid, [])
        if any((k["pid"] in gpu_apps or PIPE_RE.search(k["args"])) for k in kids):
            continue

    job_id = None
    m_md = re.search(r"run_one_md\.py\s+(\S+)", args)
    if m_md:
        job_id = m_md.group(1)
    if not job_id:
        m_jj = re.search(r"--job-json\s+\S*/([^/\s]+)/inputs/job\.json", args)
        if m_jj:
            job_id = m_jj.group(1)
    if not job_id:
        m_out = re.search(r"out_dir=(?:pathlib\.)?Path\(['\"]([^'\"]+)['\"]\)", args)
        if m_out:
            job_id = os.path.basename(m_out.group(1).rstrip("/"))
    md_metrics = extract_md_metrics(job_id, args) if (is_gpu or "md" in args.lower()) else None
    app = gpu_apps.get(pid, {})
    gpu_idx = app.get("gpu_index")
    if gpu_idx is None and (md_metrics is not None or "run_one_md.py" in args or "colab_md_worker" in args):
        gpu_idx = infer_gpu_index_from_proc(pid)
    jobs.append({
        "pid": pid,
        "ppid": row["ppid"],
        "etime": row["etime"],
        "cpu_pct": row["cpu_pct"],
        "args": args[:420],
        "is_gpu": is_gpu or (gpu_idx is not None),
        "gpu_index": gpu_idx,
        "vram_mib": app.get("used_mib"),
        "job_id": job_id,
        "md": md_metrics,
    })

print(json.dumps({
    "user": current_user,
    "gpus": gpus,
    "gpu_error": gpu_error,
    "load1": load1,
    "ncpu": ncpu,
    "disk_path": disk_path,
    "disk_avail_gb": disk_avail_gb,
    "disk_total_gb": disk_total_gb,
    "disk_used_pct": disk_used_pct,
    "jobs": jobs,
    "foreign_jobs": foreign_rows,
    "work_queue": work_queue,
    "mtgase_queue": mtgase_queue,
    "peptide_tag_chains": peptide_tag_chains,
}))
"""

_SLOT_NUM_RE = re.compile(r"(\d+)")
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")

_W16B_N174_ID_RE = re.compile(r"^w16b_wt_n174_(\d+)_m\d+_h\d+$")
_MG3V2_STAGE1_RE = re.compile(r"^mg3v2_pilot_stage1_apo_s(\d+)$")
_MG3V2_STAGE2_RE = re.compile(r"^mg3v2_(?:pilot_)?stage2(?:_3x)?(?:_s(\d+)|_(.+))?$")
_MD_W14C_RE = re.compile(r"^md_w\d+[a-z]?_(.+?)_(\d+)ns$")
_MB_RE = re.compile(r"^mb_\d+_(.+)$")

_GPU_SPEED_FACTOR = {
    "G4": 0.65,
    "A100": 1.0,
    "L4": 1.8,
    "T4": 4.2,
}
_MD_SEC_PER_NS = {
    "G4": 150.0,
    "A100": 240.0,
    "L4": 600.0,
    "T4": 1400.0,
}


@dataclass(frozen=True)
class TelemetrySample:
    """Latest GPU/VRAM telemetry sample for a Colab session."""

    gpu_pct: float | None = None
    vram_used_mib: float | None = None
    vram_total_mib: float | None = None
    vram_pct: float | None = None
    updated_mono: float = 0.0
    ok: bool = False
    error: str = ""
    project: str = ""
    manifest: str = ""
    job_id: str = ""
    job_type: str = ""
    started_utc: str = ""
    vm_state: str = ""
    done_jobs: int | None = None
    total_jobs: int | None = None
    duration_ns: float | None = None


@dataclass(frozen=True)
class RemoteHostSpec:
    """SSH target configuration for a remote compute host."""

    name: str
    label: str
    ssh_alias: str
    subtitle: str = ""


DEFAULT_REMOTE_HOSTS: tuple[RemoteHostSpec, ...] = (
    RemoteHostSpec(name="work", label="WORK", ssh_alias="work", subtitle=""),
    RemoteHostSpec(name="cloud", label="CLOUD", ssh_alias="cloud", subtitle="<GPU_HOST>"),
    RemoteHostSpec(name="cloud2", label="CLOUD2", ssh_alias="cloud2", subtitle="<BURST_HOST>"),
)


@dataclass(frozen=True)
class HostGpuInfo:
    index: int
    uuid: str
    name: str
    util_pct: float | None
    mem_used_mib: float | None
    mem_total_mib: float | None
    temp_c: float | None
    power_w: float | None


@dataclass(frozen=True)
class HostJobInfo:
    pid: int
    gpu_index: int | None
    user: str
    etime: str
    cpu_pct: float
    vram_mib: float | None
    args: str
    job_id: str | None
    is_gpu: bool
    is_foreign: bool
    md_sim_ns: float | None = None
    md_target_ns: float | None = None
    md_ns_per_day: float | None = None


@dataclass(frozen=True)
class HostTelemetrySample:
    """Latest snapshot of GPUs, jobs, load, and /data disk for a remote SSH host."""

    host_name: str
    ok: bool = False
    error: str = ""
    gpu_error: str = ""
    updated_mono: float = 0.0
    stale_from_error: bool = False
    gpus: tuple[HostGpuInfo, ...] = ()
    load1: float | None = None
    ncpu: int | None = None
    disk_path: str = "/data"
    disk_avail_gb: float | None = None
    disk_total_gb: float | None = None
    disk_used_pct: int | None = None
    jobs: tuple[HostJobInfo, ...] = ()
    work_queue: dict[str, Any] | None = None
    mtgase_queue: dict[str, Any] | None = None
    peptide_tag_chains: tuple[dict[str, Any], ...] = ()


class Ansi:
    """Standard 16-color ANSI SGR palette matching `pd_watch.sh`."""

    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled
        if enabled:
            self.rst = "\033[0m"
            self.b = "\033[1m"
            self.gray = "\033[90m"
            self.red = "\033[31m"
            self.bred = "\033[1;31m"
            self.grn = "\033[32m"
            self.bgrn = "\033[1;32m"
            self.ylw = "\033[33m"
            self.bylw = "\033[1;33m"
            self.cyn = "\033[36m"
            self.bcyn = "\033[1;36m"
            self.bwht = "\033[1;37m"
        else:
            self.rst = ""
            self.b = ""
            self.gray = ""
            self.red = ""
            self.bred = ""
            self.grn = ""
            self.bgrn = ""
            self.ylw = ""
            self.bylw = ""
            self.cyn = ""
            self.bcyn = ""
            self.bwht = ""


def strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def parse_utc_timestamp(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    raw = value.strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def format_duration(seconds: float | None) -> str:
    if seconds is None or seconds < 0:
        return "-"
    sec = int(seconds)
    if sec < 60:
        return f"{sec}s"
    if sec < 3600:
        return f"{sec // 60}m"
    if sec < 86400:
        hrs = sec // 3600
        mins = (sec % 3600) // 60
        return f"{hrs}h{mins:02d}m"
    days = sec // 86400
    hrs = (sec % 86400) // 3600
    return f"{days}d{hrs:02d}h"


def _truncate_clean(text: str, max_len: int) -> str:
    if max_len <= 0:
        return ""
    if len(text) <= max_len:
        return text
    if max_len <= 3:
        return text[:max_len]
    return text[: max_len - 2] + ".."


def format_tool_name(job_type: str | None, job_data: dict[str, Any] | None = None) -> str:
    """Map raw queue `job_type` to a concise, plain-English tool label."""
    if job_data and isinstance(job_data.get("tool_label"), str) and job_data["tool_label"].strip():
        return job_data["tool_label"].strip()[:9]
    jt = str(job_type or "").strip().lower()
    if jt in ("af3_validate", "af3", "alphafold3"):
        return "AF3"
    if jt in ("af3h", "af3_hall", "af3_hallucination"):
        return "AF3H MCMC"
    if jt in ("md", "openmm", "openmm_md"):
        return "OpenMM MD"
    if jt == "rfd4":
        return "RFD4"
    if jt in ("mpnn", "ligand_mpnn", "soluble_mpnn"):
        return "MPNN"
    return jt.upper()[:9] if jt else "-"


def format_task_description(
    job_id: str | None,
    job_data: dict[str, Any] | None = None,
    max_len: int = 38,
) -> str:
    """Translate arbitrary run/job IDs into a plain-English task summary."""
    if job_data and isinstance(job_data.get("human_label"), str) and job_data["human_label"].strip():
        return _truncate_clean(job_data["human_label"].strip(), max_len)
    if not job_id:
        return "-"

    jid = str(job_id).strip()
    low = jid.lower()
    desc: str | None = None

    if low == "w16b_wt_n174_gal3c_c173s_h9":
        desc = "WT-N174 Full Gal-3C on A3G3F"
    elif m := _W16B_N174_ID_RE.match(low):
        desc = f"WT-N174 Mini-Gal3 #{m.group(1)} on A3G3F"
    elif low.startswith("w16b_wt_n174_"):
        rest = jid[len("w16b_wt_n174_") :].replace("_", " ")
        desc = f"WT-N174 {rest} on A3G3F"
    elif m := _MG3V2_STAGE1_RE.match(low):
        batch = int(m.group(1))
        desc = f"Mini-Gal3 v2 monomers (batch {batch}/4)"
    elif low == "mg3v2_step_a_rosetta_hbnet_custom":
        desc = "Custom Rosetta HBNet trimers (3x/2x)"
    elif low == "mg3v2_step_a_hbnet_posctl":
        desc = "Mini-Gal3 v2 HBNet positive control"
    elif low == "mg3v2_step_a_stalks_5_6h":
        desc = "Mini-Gal3 v2 stalk trimers (5-6H)"
    elif m := _MG3V2_STAGE2_RE.match(low):
        batch, suffix = m.group(1), m.group(2)
        desc = "Mini-Gal3 v2 full 3x trimers"
        if batch:
            desc += f" (batch {int(batch)})"
        elif suffix:
            desc += f" ({suffix.replace('_', ' ')})"
    elif m := _MD_W14C_RE.match(low):
        core, ns = m.group(1), m.group(2)
        target = "N624" if "n624" in core else ("apo" if "apo" in core else "complex")
        clean_core = re.sub(r"(?:_(?:pos|n624|apo))+$", "", core).replace("_", " ").upper()
        desc = f"{ns}ns MD: {clean_core} on {target}"
    elif m := _MB_RE.match(low):
        tag = m.group(1)
        if "pos_n624_a3g3f" in tag:
            desc = "Positive control: N624 A3G3F"
        elif "n523" in tag:
            desc = "Counter-screen: N523 A3G3F"
        elif "bare" in tag:
            desc = "Counter-screen: bare N624"
        elif "homodimer" in tag:
            desc = "2x homodimer domain-swap check"
        elif tag == "apo":
            desc = "Apo monomer folding check"
        else:
            desc = f"Decoy screen: {tag.replace('_', ' ').upper()}"

    if desc is None:
        cleaned = re.sub(r"^(?:w\d+[a-z0-9]*_|mg3v2_|md_w\d+[a-z]?_)", "", jid)
        tokens = []
        replacements = {
            "gal3c": "Gal-3C",
            "gal3": "Gal-3",
            "hbnet": "HBNet",
            "rosetta": "Rosetta",
            "apo": "monomer fold",
            "a3g3f": "A3G3F",
            "a3g0f": "A3G0F",
            "a3g1f": "A3G1F",
            "a4g2f": "A4G2F",
            "n624": "N624",
            "n523": "N523",
            "posctl": "pos-ctrl",
        }
        for tok in cleaned.split("_"):
            if not tok:
                continue
            tl = tok.lower()
            tokens.append(replacements.get(tl, tok))
        desc = " ".join(tokens) if tokens else jid

    return _truncate_clean(desc, max_len)


def _estimate_total_seconds(job_data: dict[str, Any] | None, gpu_tier: str) -> float | None:
    if not job_data:
        return None
    if isinstance(job_data.get("est_total_s"), (int, float)) and job_data["est_total_s"] > 0:
        return float(job_data["est_total_s"])

    jt = str(job_data.get("job_type") or "").strip().lower()
    tier = (gpu_tier or "A100").upper()
    if jt in ("af3_validate", "af3", "alphafold3"):
        n_inputs = job_data.get("n_inputs")
        if not isinstance(n_inputs, (int, float)) or n_inputs <= 0:
            return None
        max_tokens = job_data.get("max_tokens")
        tok = float(max_tokens) if isinstance(max_tokens, (int, float)) and max_tokens > 0 else 256.0
        speed = _GPU_SPEED_FACTOR.get(tier, 1.5)
        sec_per_input = speed * (10.0 + 18.0 * ((tok / 256.0) ** 1.8))
        return 60.0 + float(n_inputs) * sec_per_input

    if jt in ("md", "openmm", "openmm_md"):
        ns_val = job_data.get("duration_ns")
        if not isinstance(ns_val, (int, float)):
            jid = str(job_data.get("job_id") or "")
            m = re.search(r"(\d+)ns\b", jid, re.IGNORECASE)
            ns_val = float(m.group(1)) if m else None
        if isinstance(ns_val, (int, float)) and ns_val > 0:
            return 120.0 + float(ns_val) * _MD_SEC_PER_NS.get(tier, 300.0)
    return None


def format_eta(
    slot: dict[str, Any],
    job_data: dict[str, Any] | None,
    now_utc: datetime,
) -> str:
    """Return concise human-readable ETA (e.g. `~18m left`, `finishing`, `4m elap`)."""
    raw_state = str(slot.get("state") or "").upper()
    if raw_state == "IDLE":
        idle_s = slot.get("idle_seconds")
        return f"idle {format_duration(float(idle_s))}" if isinstance(idle_s, (int, float)) else "idle"
    if raw_state != "RUNNING":
        return raw_state.lower()[:9] if raw_state else "-"

    elapsed_s: float | None = None
    if job_data:
        started = parse_utc_timestamp(job_data.get("started_utc"))
        if started is not None:
            elapsed_s = max(0.0, (now_utc - started).total_seconds())

    if job_data:
        done = job_data.get("completed_inputs") or job_data.get("done_inputs")
        total = job_data.get("n_inputs")
        if (
            isinstance(done, (int, float))
            and isinstance(total, (int, float))
            and done > 0
            and total >= done
            and elapsed_s is not None
            and elapsed_s > 5
        ):
            rem = elapsed_s * (float(total - done) / float(done))
            return "~<1m left" if rem < 60 else f"~{format_duration(rem)} left"

        gpu_tier = str(job_data.get("assigned_gpu") or slot.get("gpu_tier") or "A100")
        est_total = _estimate_total_seconds(job_data, gpu_tier)
        if est_total is not None and elapsed_s is not None:
            rem = est_total - elapsed_s
            if rem <= 0:
                return "finishing"
            if rem < 60:
                return "~<1m left"
            return f"~{format_duration(rem)} left"

    if elapsed_s is not None:
        return f"{format_duration(elapsed_s)} elap"
    vm_age = slot.get("vm_age_s")
    if isinstance(vm_age, (int, float)):
        return f"{format_duration(float(vm_age))} up"
    return "-"


def natural_slot_key(slot: dict[str, Any]) -> tuple[Any, ...]:
    name = str(slot.get("slot_name") or slot.get("session_name") or "")
    parts = [int(p) if p.isdigit() else p for p in _SLOT_NUM_RE.split(name)]
    return tuple((0, p) if isinstance(p, int) else (1, p) for p in parts)


def render_bar(pct: float | None, width: int, col: str, a: Ansi) -> str:
    if pct is None:
        return f"[{a.gray}{'·' * width}{a.rst}]"
    clamped = max(0.0, min(100.0, float(pct)))
    filled = int((clamped * width / 100.0) + 0.5)
    filled = max(0, min(width, filled))
    if clamped > 0 and filled == 0:
        filled = 1
    out = f"[{col}{'█' * filled}"
    if filled < width:
        out += f"{a.rst}{a.gray}{'░' * (width - filled)}"
    out += f"{a.rst}]"
    return out


def read_json_safe(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def find_colab_bin() -> str | None:
    found = shutil.which("colab")
    if found:
        return found
    candidate = Path.home() / ".local" / "bin" / "colab"
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return str(candidate)
    return None


def parse_nvsmi_output(stdout: str) -> TelemetrySample | None:
    """Parse `__NVSMI__=util, mem_used, mem_total` (and optional `__META__=`) from `colab exec`."""
    target_line = ""
    meta: dict[str, Any] = {}
    for line in stdout.splitlines():
        s = line.strip()
        if s.startswith("__NVSMI__=") and not target_line:
            target_line = s[len("__NVSMI__=") :].strip()
        elif s.startswith("__META__="):
            try:
                parsed = json.loads(s[len("__META__=") :].strip())
                if isinstance(parsed, dict):
                    meta = parsed
            except (json.JSONDecodeError, TypeError, ValueError):
                pass
    if not target_line:
        for line in stdout.splitlines():
            s = line.strip()
            if s.count(",") >= 2 and not s.startswith("__META__="):
                target_line = s
                break
    if not target_line:
        return None
    parts = [p.strip() for p in target_line.split(",")]
    if len(parts) < 3:
        return None
    try:
        gpu_pct = float(parts[0])
        used_mib = float(parts[1])
        total_mib = float(parts[2])
    except ValueError:
        return None
    vram_pct = (used_mib * 100.0 / total_mib) if total_mib > 0 else 0.0
    return TelemetrySample(
        gpu_pct=gpu_pct,
        vram_used_mib=used_mib,
        vram_total_mib=total_mib,
        vram_pct=vram_pct,
        updated_mono=time.monotonic(),
        ok=True,
        project=str(meta.get("project") or ""),
        manifest=str(meta.get("manifest") or ""),
        job_id=str(meta.get("job_id") or ""),
        job_type=str(meta.get("job_type") or ""),
        started_utc=str(meta.get("started_utc") or ""),
        vm_state=str(meta.get("vm_state") or ""),
        done_jobs=_as_int(meta.get("done_jobs")),
        total_jobs=_as_int(meta.get("total_jobs")),
        duration_ns=_as_float(meta.get("duration_ns")),
    )


_TIER_DEFAULT_VRAM_GB = {
    "G4": 96.0,
    "H100": 80.0,
    "A100": 40.0,
    "L4": 22.5,
    "T4": 15.0,
}


def _normalize_colab_tier(entry: dict[str, Any]) -> str:
    acc = str(entry.get("accelerator") or "").strip().upper()
    ep = str(entry.get("endpoint") or "").strip().upper()
    combined = f"{acc} {ep}"
    if "A100" in combined:
        return "A100"
    if "G4" in combined or "RTX_PRO_6000" in combined or "BLACKWELL" in combined:
        return "G4"
    if "L4" in combined:
        return "L4"
    if "H100" in combined:
        return "H100"
    if "T4" in combined:
        return "T4"
    if acc:
        return acc[:4]
    var = str(entry.get("variant") or "").strip().upper()
    return var[:4] if var else "?"


def _infer_project_from_session_name(session_name: str) -> str:
    low = session_name.strip().lower()
    if low.startswith(("pt-", "peptide")):
        return "peptide_tag"
    if low.startswith(("mtg-", "mtgase")):
        return "mTGase"
    if low.startswith(("w1", "gb-", "glyco")):
        return "glyco_binders"
    return ""


def read_colab_sessions(colab_config: Path = DEFAULT_COLAB_CONFIG) -> list[dict[str, Any]]:
    """Read live colab-cli sessions safely (ignoring tokens/secrets)."""
    raw = read_json_safe(colab_config)
    if not raw:
        return []
    slots: list[dict[str, Any]] = []
    for key, val in raw.items():
        if not isinstance(val, dict):
            continue
        sess_name = str(val.get("name") or key or "").strip()
        if not sess_name:
            continue
        tier = _normalize_colab_tier(val)
        vram_gb = _TIER_DEFAULT_VRAM_GB.get(tier)
        shape = str(val.get("machine_shape") or "").strip()
        slot: dict[str, Any] = {
            "slot_name": sess_name,
            "session_name": sess_name,
            "gpu_tier": tier,
            "state": "ACTIVE",
            "vram_gb": vram_gb,
            "machine_shape": shape,
            "project": _infer_project_from_session_name(sess_name),
            "_from_colab_cli": True,
        }
        slots.append(slot)
    slots.sort(key=natural_slot_key)
    return slots


def parse_colab_usage_output(stdout: str) -> dict[str, Any] | None:
    """Parse `colab usage` output into balance_cu, usage_rate_cu_hr, and active_assignments."""
    if not stdout:
        return None
    out: dict[str, Any] = {}
    m_bal = re.search(r"Current\s+balance:\s*([0-9]+(?:\.[0-9]+)?)\s*compute\s+units?", stdout, re.IGNORECASE)
    if m_bal:
        out["balance_cu"] = float(m_bal.group(1))
    m_rate = re.search(r"Usage\s+rate:\s*([0-9]+(?:\.[0-9]+)?)\s*/hr", stdout, re.IGNORECASE)
    if m_rate:
        out["usage_rate_cu_hr"] = float(m_rate.group(1))
    m_act = re.search(r"Active\s+assignments:\s*(\d+)", stdout, re.IGNORECASE)
    if m_act:
        out["active_assignments"] = int(m_act.group(1))
    if "balance_cu" not in out and "usage_rate_cu_hr" not in out:
        return None
    return out


def probe_colab_usage(
    *,
    colab_bin: str | None = None,
    colab_config: Path = DEFAULT_COLAB_CONFIG,
    timeout_s: float = 8.0,
) -> dict[str, Any] | None:
    """Query `colab usage` with bounded timeout; returns None on any error."""
    bin_path = colab_bin or find_colab_bin()
    if not bin_path:
        return None
    cmd = [bin_path]
    if colab_config.is_file():
        cmd.extend(["--auth=oauth2", "--config", str(colab_config)])
    cmd.append("usage")
    try:
        res = subprocess.run(cmd, text=True, capture_output=True, timeout=timeout_s, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return parse_colab_usage_output((res.stdout or "") + "\n" + (res.stderr or ""))


class ColabUsagePoller:
    """Background cached poller for `colab usage` so 1s UI refresh never blocks."""

    def __init__(
        self,
        probe_fn: Callable[[], dict[str, Any] | None],
        *,
        refresh_interval_s: float = 60.0,
    ) -> None:
        self._probe_fn = probe_fn
        self._refresh_interval_s = max(5.0, float(refresh_interval_s))
        self._lock = threading.Lock()
        self._usage: dict[str, Any] | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def snapshot(self) -> dict[str, Any] | None:
        with self._lock:
            return dict(self._usage) if self._usage else None

    def probe_once(self) -> dict[str, Any] | None:
        try:
            res = self._probe_fn()
        except Exception:
            res = None
        if res:
            with self._lock:
                self._usage = dict(res)
        return self.snapshot()

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="colab-usage-poller", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    def _run(self) -> None:
        while not self._stop.is_set():
            self.probe_once()
            self._stop.wait(timeout=self._refresh_interval_s)


def _is_pool_stale_and_inactive(
    pool_data: dict[str, Any] | None,
    now_utc: datetime | None = None,
) -> bool:
    if not pool_data:
        return True
    if pool_data.get("active_slots"):
        return False
    if _pid_alive(pool_data.get("daemon_pid")):
        return False
    now = now_utc or datetime.now(timezone.utc)
    updated_dt = parse_utc_timestamp(pool_data.get("updated_utc"))
    if updated_dt is None:
        return True
    return (now - updated_dt).total_seconds() > 300.0


def detect_project_from_cwd(cwd: Path | None = None) -> str | None:
    """Detect `<project>` from CWD components under `.../protein-design/<project>`."""
    cur = (cwd or Path.cwd()).resolve()
    parts = cur.parts
    for idx, part in enumerate(parts):
        if part == "protein-design" and idx + 1 < len(parts):
            cand = parts[idx + 1]
            if cand in _NON_PROJECT_DIRS or cand.startswith("."):
                return None
            if cand == "factorC-binder" and idx + 2 < len(parts) and parts[idx + 2] == "glyco_binders":
                return "glyco_binders"
            return cand
    return None


def _normalize_project_name(raw: str) -> str | None:
    low = raw.strip().lower()
    if not low or low == "none":
        return None
    if low == "all":
        return "all"
    aliases = {
        "peptide_tag": "peptide_tag",
        "peptide-tag": "peptide_tag",
        "mtgase": "mTGase",
        "glyco_binders": "glyco_binders",
        "glyco-binders": "glyco_binders",
    }
    return aliases.get(low, raw.strip())


def resolve_project_scope(
    project_arg: str | None,
    all_queues_flag: bool,
    cwd: Path | None = None,
) -> tuple[str | None, bool, str]:
    """Return `(project, all_queues, display_label)` from `--project`, `--all-queues`, and CWD."""
    detected = detect_project_from_cwd(cwd)
    if project_arg is not None:
        norm = _normalize_project_name(project_arg)
        if norm == "all":
            return None, True, "all"
        project = norm
        all_queues = bool(all_queues_flag)
    else:
        project = detected
        all_queues = bool(all_queues_flag)
    if all_queues:
        display = f"{project} (all queues)" if project else "all"
    else:
        display = project or "none"
    return project, all_queues, display


def discover_colab_config_path(
    raw_colab_arg: Path,
    pool_path: Path | None,
) -> Path:
    """Resolve the active colab-cli sessions.json, preferring the pool's sibling config when default is used."""
    if raw_colab_arg != DEFAULT_COLAB_CONFIG:
        return raw_colab_arg
    if pool_path is not None:
        cand = pool_path.parent / "colab_sessions.json"
        if cand.is_file() and read_json_safe(cand):
            return cand
    return raw_colab_arg


def _pick_best_pool_status(candidates: list[Path]) -> Path | None:
    seen: set[Path] = set()
    best_path: Path | None = None
    best_score: tuple[int, float] = (-1, -1.0)
    for cand in candidates:
        try:
            rcand = cand.resolve()
        except OSError:
            rcand = cand
        if rcand in seen or not cand.is_file():
            continue
        seen.add(rcand)
        data = read_json_safe(cand)
        if data is None:
            continue
        active_score = 1 if (data.get("active_slots") or _pid_alive(data.get("daemon_pid"))) else 0
        upd = parse_utc_timestamp(data.get("updated_utc"))
        if upd is not None:
            ts = upd.timestamp()
        else:
            try:
                ts = cand.stat().st_mtime
            except OSError:
                ts = 0.0
        score = (active_score, ts)
        if score > best_score:
            best_score = score
            best_path = cand
    return best_path


def discover_pool_status_path(
    pool_path: Path,
    *,
    project: str | None = None,
    all_queues: bool = False,
) -> Path | None:
    """Resolve pool status path scoped to `project` (or all projects if `all_queues`)."""
    if pool_path != DEFAULT_POOL_STATUS:
        return pool_path

    cwd = Path.cwd()
    cwd_proj = detect_project_from_cwd(cwd)

    if all_queues:
        candidates: list[Path] = [
            cwd / "runs" / "colab_md_queue" / "pool_status.json",
            cwd / "logs" / "colab_pool_status.json",
            cwd / "glyco_binders" / "logs" / "colab_pool_status.json",
            DEFAULT_POOL_STATUS,
        ]
        try:
            candidates.extend(sorted(HUB_ROOT.glob("*/runs/colab_md_queue/pool_status.json")))
            candidates.extend(sorted(HUB_ROOT.glob("*/logs/colab_pool_status.json")))
            candidates.extend(sorted(HUB_ROOT.glob("*/glyco_binders/logs/colab_pool_status.json")))
        except OSError:
            pass
        return _pick_best_pool_status(candidates)

    if project is not None:
        candidates = []
        if cwd_proj == project:
            candidates.extend([
                cwd / "runs" / "colab_md_queue" / "pool_status.json",
                cwd / "logs" / "colab_pool_status.json",
            ])
            if project == "glyco_binders":
                candidates.append(cwd / "glyco_binders" / "logs" / "colab_pool_status.json")
        proj_dir = HUB_ROOT / project
        candidates.extend([
            proj_dir / "runs" / "colab_md_queue" / "pool_status.json",
            proj_dir / "logs" / "colab_pool_status.json",
        ])
        if project == "glyco_binders":
            candidates.append(HUB_ROOT / "factorC-binder" / "glyco_binders" / "logs" / "colab_pool_status.json")
        return _pick_best_pool_status(candidates)

    return _pick_best_pool_status([
        cwd / "runs" / "colab_md_queue" / "pool_status.json",
        cwd / "logs" / "colab_pool_status.json",
    ])


def discover_tpu_status_path(
    tpu_path: Path,
    *,
    project: str | None = None,
    all_queues: bool = False,
) -> Path | None:
    """Resolve `tpu_v6e1_status.json` only when in `glyco_binders`, `--all-queues`, or explicit override."""
    if tpu_path != DEFAULT_TPU_STATUS:
        return tpu_path
    if project != "glyco_binders" and not all_queues:
        return None
    cwd = Path.cwd()
    candidates = [
        cwd / "logs" / "tpu_v6e1_status.json",
        cwd / "glyco_binders" / "logs" / "tpu_v6e1_status.json",
        DEFAULT_TPU_STATUS,
        HUB_ROOT / "factorC-binder" / "glyco_binders" / "logs" / "tpu_v6e1_status.json",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def merge_pool_and_colab_sessions(
    pool_data: dict[str, Any] | None,
    colab_sessions: list[dict[str, Any]],
    usage_data: dict[str, Any] | None = None,
    *,
    prefer_colab_when_pool_dead: bool = True,
    now_utc: datetime | None = None,
) -> dict[str, Any] | None:
    """Combine project `colab_pool_status.json` with live `~/.config/colab-cli/sessions.json`."""
    if pool_data is None and not colab_sessions:
        return None

    if pool_data is None or (
        prefer_colab_when_pool_dead
        and colab_sessions
        and _is_pool_stale_and_inactive(pool_data, now_utc=now_utc)
    ):
        merged: dict[str, Any] = {
            "_source": "colab-cli",
            "active_slots": [dict(s) for s in colab_sessions],
            "colab_usage": dict(usage_data) if usage_data else {},
        }
        if usage_data and isinstance(usage_data.get("usage_rate_cu_hr"), (int, float)):
            merged["usage_rate_cu_hr"] = usage_data["usage_rate_cu_hr"]
        return merged

    merged = dict(pool_data)
    if colab_sessions:
        existing_slots = list(merged.get("active_slots") or [])
        existing_names = {
            str(sl.get("session_name") or sl.get("slot_name") or "").strip()
            for sl in existing_slots
        }
        extras = [dict(s) for s in colab_sessions if s.get("session_name") not in existing_names]
        if extras:
            merged["active_slots"] = existing_slots + extras

    if usage_data:
        upd = parse_utc_timestamp(merged.get("updated_utc"))
        now = now_utc or datetime.now(timezone.utc)
        pool_is_old = upd is None or (now - upd).total_seconds() > 90.0
        if not merged.get("colab_usage") or pool_is_old:
            cur_usage = dict(merged.get("colab_usage") or {})
            if "balance_cu" in usage_data:
                cur_usage["balance_cu"] = usage_data["balance_cu"]
            if "usage_rate_cu_hr" in usage_data:
                cur_usage["usage_rate_cu_hr"] = usage_data["usage_rate_cu_hr"]
                merged["usage_rate_cu_hr"] = usage_data["usage_rate_cu_hr"]
            merged["colab_usage"] = cur_usage
    return merged


def probe_vm_nvsmi(
    session_name: str,
    *,
    colab_bin: str | None = None,
    colab_config: Path = DEFAULT_COLAB_CONFIG,
    timeout_s: float = 6.0,
) -> TelemetrySample:
    """Query one live Colab VM via `colab exec` with a bounded timeout."""
    bin_path = colab_bin or find_colab_bin()
    if not bin_path:
        return TelemetrySample(updated_mono=time.monotonic(), ok=False, error="no colab cli")
    cmd = [bin_path]
    if colab_config.is_file():
        cmd.extend(["--auth=oauth2", "--config", str(colab_config)])
    cmd.extend(["exec", "-s", session_name, "--timeout", str(max(1, int(timeout_s)))])
    try:
        res = subprocess.run(
            cmd,
            input=REMOTE_NVSMI_PY,
            text=True,
            capture_output=True,
            timeout=timeout_s + 2.0,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return TelemetrySample(updated_mono=time.monotonic(), ok=False, error="timeout")
    except OSError as exc:
        return TelemetrySample(updated_mono=time.monotonic(), ok=False, error=exc.__class__.__name__)

    sample = parse_nvsmi_output(res.stdout)
    if sample is not None:
        return sample
    err = (res.stderr or res.stdout or f"rc={res.returncode}").strip().splitlines()
    msg = err[-1][:40] if err else f"rc={res.returncode}"
    return TelemetrySample(updated_mono=time.monotonic(), ok=False, error=msg)


class TelemetryPoller:
    """Background thread pool polling GPU% and VRAM% without blocking the 1s UI."""

    def __init__(
        self,
        probe_fn: Callable[[str], TelemetrySample],
        *,
        probe_interval_s: float = 4.0,
        max_workers: int = 8,
    ) -> None:
        self._probe_fn = probe_fn
        self._probe_interval_s = max(1.0, float(probe_interval_s))
        self._max_workers = max(1, int(max_workers))
        self._lock = threading.Lock()
        self._sessions: list[str] = []
        self._samples: dict[str, TelemetrySample] = {}
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def set_sessions(self, sessions: list[str]) -> None:
        deduped = list(dict.fromkeys(s for s in sessions if s))
        with self._lock:
            changed = set(deduped) - set(self._samples.keys())
            self._sessions = deduped
        if changed:
            self._wake.set()

    def snapshot(self) -> dict[str, TelemetrySample]:
        with self._lock:
            return dict(self._samples)

    def probe_once(self, sessions: list[str], timeout_s: float = 8.0) -> dict[str, TelemetrySample]:
        deduped = list(dict.fromkeys(s for s in sessions if s))
        if not deduped:
            return {}
        results: dict[str, TelemetrySample] = {}
        workers = min(self._max_workers, len(deduped))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(self._probe_fn, s): s for s in deduped}
            try:
                for fut in as_completed(futs, timeout=timeout_s):
                    sess = futs[fut]
                    try:
                        results[sess] = fut.result()
                    except Exception as exc:  # pragma: no cover - defensive
                        results[sess] = TelemetrySample(
                            updated_mono=time.monotonic(), ok=False, error=str(exc)[:30]
                        )
            except TimeoutError:
                pass
            for fut, sess in futs.items():
                if sess not in results:
                    results[sess] = TelemetrySample(
                        updated_mono=time.monotonic(), ok=False, error="timeout"
                    )
        with self._lock:
            for sess, sample in results.items():
                self._update_sample_locked(sess, sample)
            return dict(self._samples)

    def _update_sample_locked(self, sess: str, sample: TelemetrySample) -> None:
        prev = self._samples.get(sess)
        if sample.ok:
            self._samples[sess] = sample
        elif prev is not None and prev.ok and (sample.updated_mono - prev.updated_mono) <= 25.0:
            return
        else:
            self._samples[sess] = sample

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="colab-nvsmi-poller", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    def _run(self) -> None:
        last_probe = 0.0
        while not self._stop.is_set():
            with self._lock:
                sessions = list(self._sessions)
                missing = [s for s in sessions if s not in self._samples]
            now = time.monotonic()
            if sessions and (missing or (now - last_probe) >= self._probe_interval_s):
                targets = missing if (missing and (now - last_probe) < self._probe_interval_s) else sessions
                self.probe_once(targets)
                last_probe = time.monotonic()
            self._wake.wait(timeout=0.5)
            self._wake.clear()


def _headless_ssh_env() -> dict[str, str]:
    env = dict(os.environ)
    env.pop("DISPLAY", None)
    env.pop("SSH_ASKPASS", None)
    env["SSH_ASKPASS_REQUIRE"] = "never"
    return env


def _as_float(val: Any) -> float | None:
    if isinstance(val, (int, float)):
        return float(val)
    return None


def _as_int(val: Any) -> int | None:
    if isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return int(val)
    return None


def parse_remote_host_payload(
    host_name: str,
    stdout: str,
    *,
    now_mono: float | None = None,
) -> HostTelemetrySample | None:
    """Parse JSON payload emitted by `REMOTE_HOST_PROBE_PY`."""
    raw = None
    for line in reversed(stdout.splitlines()):
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                raw = json.loads(s)
                break
            except json.JSONDecodeError:
                continue
    if not isinstance(raw, dict):
        return None

    gpus: list[HostGpuInfo] = []
    for g in raw.get("gpus") or []:
        if not isinstance(g, dict):
            continue
        idx = _as_int(g.get("index"))
        if idx is None:
            continue
        gpus.append(
            HostGpuInfo(
                index=idx,
                uuid=str(g.get("uuid") or ""),
                name=str(g.get("name") or "GPU"),
                util_pct=_as_float(g.get("util_pct")),
                mem_used_mib=_as_float(g.get("mem_used_mib")),
                mem_total_mib=_as_float(g.get("mem_total_mib")),
                temp_c=_as_float(g.get("temp_c")),
                power_w=_as_float(g.get("power_w")),
            )
        )
    gpus.sort(key=lambda x: x.index)

    jobs: list[HostJobInfo] = []
    for j in raw.get("jobs") or []:
        if not isinstance(j, dict):
            continue
        pid = _as_int(j.get("pid"))
        if pid is None:
            continue
        md = j.get("md") if isinstance(j.get("md"), dict) else {}
        jobs.append(
            HostJobInfo(
                pid=pid,
                gpu_index=_as_int(j.get("gpu_index")),
                user=str(j.get("user") or raw.get("user") or "<USER>"),
                etime=str(j.get("etime") or "-"),
                cpu_pct=_as_float(j.get("cpu_pct")) or 0.0,
                vram_mib=_as_float(j.get("vram_mib")),
                args=str(j.get("args") or ""),
                job_id=str(j["job_id"]) if j.get("job_id") else None,
                is_gpu=bool(j.get("is_gpu")),
                is_foreign=False,
                md_sim_ns=_as_float(md.get("sim_time_ns")),
                md_target_ns=_as_float(md.get("target_ns")),
                md_ns_per_day=_as_float(md.get("ns_per_day")),
            )
        )

    for fj in raw.get("foreign_jobs") or []:
        if not isinstance(fj, dict):
            continue
        pid = _as_int(fj.get("pid"))
        if pid is None:
            continue
        jobs.append(
            HostJobInfo(
                pid=pid,
                gpu_index=_as_int(fj.get("gpu_index")),
                user=str(fj.get("user") or "other"),
                etime=str(fj.get("etime") or "-"),
                cpu_pct=_as_float(fj.get("cpu_pct")) or 0.0,
                vram_mib=_as_float(fj.get("used_mib")),
                args=str(fj.get("comm") or "foreign"),
                job_id=None,
                is_gpu=True,
                is_foreign=True,
            )
        )

    wq = raw.get("work_queue")
    mq = raw.get("mtgase_queue")
    pt_chains = tuple(
        c for c in (raw.get("peptide_tag_chains") or []) if isinstance(c, dict)
    )
    return HostTelemetrySample(
        host_name=host_name,
        ok=True,
        error="",
        gpu_error=str(raw.get("gpu_error") or ""),
        updated_mono=now_mono if now_mono is not None else time.monotonic(),
        stale_from_error=False,
        gpus=tuple(gpus),
        load1=_as_float(raw.get("load1")),
        ncpu=_as_int(raw.get("ncpu")),
        disk_path=str(raw.get("disk_path") or "/data"),
        disk_avail_gb=_as_float(raw.get("disk_avail_gb")),
        disk_total_gb=_as_float(raw.get("disk_total_gb")),
        disk_used_pct=_as_int(raw.get("disk_used_pct")),
        jobs=tuple(jobs),
        work_queue=wq if isinstance(wq, dict) else None,
        mtgase_queue=mq if isinstance(mq, dict) else None,
        peptide_tag_chains=pt_chains,
    )


def probe_remote_host(
    spec: RemoteHostSpec,
    *,
    connect_timeout_s: float = 4.0,
    timeout_s: float = 6.0,
    probe_glyco_wq: bool = False,
    probe_mtgase_q: bool = False,
    probe_peptide_tag_q: bool = False,
) -> HostTelemetrySample:
    """Query one SSH compute host (`work` or `cloud`) with bounded headless SSH."""
    probe_script = (
        f"PROBE_GLYCO_WQ = {bool(probe_glyco_wq)!r}\n"
        f"PROBE_MTGASE_Q = {bool(probe_mtgase_q)!r}\n"
        f"PROBE_PEPTIDE_TAG_Q = {bool(probe_peptide_tag_q)!r}\n"
        + REMOTE_HOST_PROBE_PY
    )
    cmd = [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        f"ConnectTimeout={max(1, int(connect_timeout_s))}",
        spec.ssh_alias,
        "python3",
        "-",
    ]
    try:
        res = subprocess.run(
            cmd,
            input=probe_script,
            text=True,
            capture_output=True,
            timeout=timeout_s,
            env=_headless_ssh_env(),
            check=False,
        )
    except subprocess.TimeoutExpired:
        return HostTelemetrySample(
            host_name=spec.name,
            ok=False,
            error="timeout",
            updated_mono=time.monotonic(),
        )
    except OSError as exc:
        return HostTelemetrySample(
            host_name=spec.name,
            ok=False,
            error=exc.__class__.__name__,
            updated_mono=time.monotonic(),
        )

    sample = parse_remote_host_payload(spec.name, res.stdout)
    if sample is not None:
        return sample
    err_lines = (res.stderr or res.stdout or f"rc={res.returncode}").strip().splitlines()
    msg = _truncate_clean(err_lines[-1], 36) if err_lines else f"rc={res.returncode}"
    return HostTelemetrySample(
        host_name=spec.name,
        ok=False,
        error=msg,
        updated_mono=time.monotonic(),
    )


class HostTelemetryPoller:
    """Background poller for `work` and `cloud` SSH compute hosts."""

    def __init__(
        self,
        hosts: tuple[RemoteHostSpec, ...],
        probe_fn: Callable[[RemoteHostSpec], HostTelemetrySample],
        *,
        probe_interval_s: float = 4.0,
    ) -> None:
        self._hosts = hosts
        self._probe_fn = probe_fn
        self._probe_interval_s = max(1.0, float(probe_interval_s))
        self._lock = threading.Lock()
        self._samples: dict[str, HostTelemetrySample] = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def snapshot(self) -> dict[str, HostTelemetrySample]:
        with self._lock:
            return dict(self._samples)

    def probe_once(self, timeout_s: float = 7.0) -> dict[str, HostTelemetrySample]:
        if not self._hosts:
            return {}
        results: dict[str, HostTelemetrySample] = {}
        with ThreadPoolExecutor(max_workers=len(self._hosts)) as pool:
            futs = {pool.submit(self._probe_fn, h): h for h in self._hosts}
            try:
                for fut in as_completed(futs, timeout=timeout_s):
                    host = futs[fut]
                    try:
                        results[host.name] = fut.result()
                    except Exception as exc:  # pragma: no cover - defensive
                        results[host.name] = HostTelemetrySample(
                            host_name=host.name,
                            ok=False,
                            error=str(exc)[:30],
                            updated_mono=time.monotonic(),
                        )
            except TimeoutError:
                pass
            for fut, host in futs.items():
                if host.name not in results:
                    results[host.name] = HostTelemetrySample(
                        host_name=host.name,
                        ok=False,
                        error="timeout",
                        updated_mono=time.monotonic(),
                    )
        with self._lock:
            for name, sample in results.items():
                self._update_sample_locked(name, sample)
            return dict(self._samples)

    def _update_sample_locked(self, name: str, sample: HostTelemetrySample) -> None:
        prev = self._samples.get(name)
        if sample.ok:
            self._samples[name] = sample
        elif prev is not None and prev.ok and (sample.updated_mono - prev.updated_mono) <= 25.0:
            self._samples[name] = HostTelemetrySample(
                host_name=prev.host_name,
                ok=True,
                error=sample.error,
                gpu_error=prev.gpu_error,
                updated_mono=prev.updated_mono,
                stale_from_error=True,
                gpus=prev.gpus,
                load1=prev.load1,
                ncpu=prev.ncpu,
                disk_path=prev.disk_path,
                disk_avail_gb=prev.disk_avail_gb,
                disk_total_gb=prev.disk_total_gb,
                disk_used_pct=prev.disk_used_pct,
                jobs=prev.jobs,
                work_queue=prev.work_queue,
                mtgase_queue=prev.mtgase_queue,
                peptide_tag_chains=prev.peptide_tag_chains,
            )
        else:
            self._samples[name] = sample

    def start(self) -> None:
        if self._thread is not None or not self._hosts:
            return
        self._thread = threading.Thread(target=self._run, name="host-ssh-poller", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    def _run(self) -> None:
        last_probe = 0.0
        while not self._stop.is_set():
            now = time.monotonic()
            if (now - last_probe) >= self._probe_interval_s:
                self.probe_once()
                last_probe = time.monotonic()
            self._stop.wait(timeout=0.5)


def _pid_alive(pid: Any) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _short_state(state: str) -> str:
    up = state.upper()
    mapping = {
        "RUNNING": "RUN",
        "IDLE": "IDLE",
        "ACTIVE": "ACT",
        "ALLOCATING": "BOOT",
        "WARMING": "WARM",
        "DRAINING": "DRN",
        "EMPTY": "EMP",
    }
    return mapping.get(up, up[:4] or "?")


def _compact_slot_name(slot_name: str, compact: bool) -> str:
    if not compact:
        return slot_name
    m = re.search(r"slot(\d+)$", slot_name)
    if m:
        return f"s{m.group(1)}"
    return slot_name.replace("w15-", "")


def _format_host_gpu_model(name: str) -> str:
    s = name.strip()
    s = re.sub(r"^NVIDIA\s+(?:GeForce\s+)?", "", s)
    s = s.replace("-SXM4-80GB", "-80G").replace("-SXM4-40GB", "-40G")
    return s or "GPU"


def _format_disk_gb(avail_gb: float | None, total_gb: float | None, used_pct: int | None) -> str:
    if avail_gb is None or total_gb is None:
        return "disk n/a"
    if total_gb >= 1024.0:
        a_txt = f"{avail_gb / 1024.0:.1f}T"
        t_txt = f"{total_gb / 1024.0:.1f}T"
    else:
        a_txt = f"{avail_gb:.0f}G"
        t_txt = f"{total_gb:.0f}G"
    pct_txt = f" ({used_pct}% used)" if used_pct is not None else ""
    return f"{a_txt}/{t_txt} free{pct_txt}"


def _format_host_job_tool_and_task(job: HostJobInfo, max_len: int) -> tuple[str, str]:
    if job.is_foreign:
        return ("FOREIGN", _truncate_clean(f"{job.args}({job.user})", max_len))

    args = job.args
    low = args.lower()
    if "run_one_md.py" in low or "colab_md_worker" in low or "run_colab_stage_md" in low or "openmm" in low:
        tool = "OpenMM MD"
    elif "run_af3" in low or "run_alphafold" in low:
        tool = "AF3H MCMC" if "af3h" in low else "AF3"
    elif "rfd4" in low:
        tool = "RFD4"
    elif "mpnn" in low:
        tool = "MPNN"
    elif "reglyco" in low:
        tool = "Reglyco"
    elif "run_work_queue" in low or "mtgase_gpu_runner" in low:
        tool = "Queue"
    elif "build_thioester_params" in low:
        tool = "Params"
    elif "prep_gate0" in low or "run_gate0" in low:
        tool = "Gate0"
    elif "uv pip install" in low or "mamba create" in low:
        tool = "Setup"
    else:
        tool = "Python" if "python" in low else "Job"

    if job.job_id:
        lbl = job.job_id
        if lbl.startswith("md_"):
            lbl = lbl[3:]
        elif lbl.startswith("colab_"):
            lbl = lbl[6:]
        lbl = re.sub(r"_n624_a3g3f_\d+ns(?:_ext)?$", "", lbl)
        return (tool, _truncate_clean(lbl, max_len))

    if "uv pip install" in low:
        m = re.search(r"uv pip install.*?(\S+)$", args)
        pkg = m.group(1) if m else "pkgs"
        return (tool, _truncate_clean(f"uv pip install {pkg}", max_len))

    m_py = re.search(r"([A-Za-z0-9_.-]+\.(?:py|sh))", args)
    if m_py:
        return (tool, _truncate_clean(m_py.group(1), max_len))
    return (tool, _truncate_clean(args.split()[0] if args.split() else "job", max_len))


def _format_host_prog_eta(job: HostJobInfo) -> tuple[str, bool]:
    """Return `(prog_eta_str, is_active_eta)` for a remote host job."""
    if job.md_sim_ns is not None and job.md_target_ns is not None and job.md_target_ns > 0:
        sim = job.md_sim_ns
        tgt = job.md_target_ns
        sim_txt = f"{sim:.1f}" if sim < 100 else f"{sim:.0f}"
        tgt_txt = f"{tgt:.0f}ns"
        eta_part = ""
        if job.md_ns_per_day and job.md_ns_per_day > 0 and tgt > sim:
            rem_s = ((tgt - sim) / job.md_ns_per_day) * 86400.0
            eta_part = f" ~{format_duration(rem_s)}"
        elif sim >= tgt:
            eta_part = " done"
        return (f"{sim_txt}/{tgt_txt}{eta_part}", True)
    return (job.etime.strip() or "-", False)


def render_remote_host(
    spec: RemoteHostSpec,
    sample: HostTelemetrySample | None,
    *,
    now_utc: datetime,
    cols: int,
    a: Ansi,
    probe_enabled: bool,
    show_glyco_queue: bool = False,
) -> list[str]:
    """Render one remote SSH compute host (`WORK` or `CLOUD`) in `pd_watch` + `colab_watch` style."""
    utc_str = now_utc.strftime("%H:%M:%S UTC")
    lines: list[str] = []
    sub_tag = f" ({spec.subtitle})" if spec.subtitle else ""

    if not probe_enabled:
        lines.append(
            f"{a.bcyn}{spec.label}{a.rst}{a.gray}{sub_tag}{a.rst}  {a.bwht}{utc_str}{a.rst} | "
            f"{a.gray}[PROBE OFF]{a.rst}"
        )
        return lines

    if sample is None:
        lines.append(
            f"{a.bcyn}{spec.label}{a.rst}{a.gray}{sub_tag}{a.rst}  {a.bwht}{utc_str}{a.rst} | "
            f"{a.gray}[PROBING...]{a.rst}"
        )
        return lines

    if not sample.ok:
        err = sample.error or "unreachable"
        lines.append(
            f"{a.bcyn}{spec.label}{a.rst}{a.gray}{sub_tag}{a.rst}  {a.bwht}{utc_str}{a.rst} | "
            f"{a.bred}[OFFLINE: {_truncate_clean(err, 36)}]{a.rst}"
        )
        return lines

    gpu_counts: dict[str, int] = {}
    for g in sample.gpus:
        model = _format_host_gpu_model(g.name)
        gpu_counts[model] = gpu_counts.get(model, 0) + 1
    gpu_summary = ", ".join(f"{cnt}× {m}" for m, cnt in gpu_counts.items()) or "no GPU"

    own_jobs = [j for j in sample.jobs if not j.is_foreign]
    foreign_jobs = [j for j in sample.jobs if j.is_foreign]
    any_gpu_active = any((g.util_pct or 0.0) >= 5.0 for g in sample.gpus)
    if own_jobs or any_gpu_active:
        overall_state, state_col = "RUNNING", a.bgrn
    elif foreign_jobs:
        overall_state, state_col = "FOREIGN", a.bylw
    else:
        overall_state, state_col = "IDLE", a.bylw

    stale_tag = ""
    if sample.stale_from_error:
        age_s = int(max(0.0, time.monotonic() - sample.updated_mono))
        stale_tag = f" {a.bylw}(stale {format_duration(age_s)}){a.rst}"

    load_str = (
        f"load {sample.load1:.1f}/{sample.ncpu}c"
        if (sample.load1 is not None and sample.ncpu is not None)
        else "load n/a"
    )
    disk_txt = _format_disk_gb(sample.disk_avail_gb, sample.disk_total_gb, sample.disk_used_pct)
    if sample.disk_used_pct is not None and sample.disk_used_pct >= 95:
        disk_col = a.bred
    elif sample.disk_used_pct is not None and sample.disk_used_pct >= 85:
        disk_col = a.bylw
    else:
        disk_col = a.cyn

    header = (
        f"{a.bcyn}{spec.label}{a.rst}{a.gray}{sub_tag}{a.rst}  "
        f"{a.bwht}{utc_str}{a.rst}{stale_tag} | "
        f"{a.cyn}{gpu_summary}{a.rst} [{state_col}{overall_state}{a.rst}] | "
        f"{load_str} | {a.b}{sample.disk_path}{a.rst} {disk_col}{disk_txt}{a.rst}"
    )
    lines.append(header)

    if sample.gpu_error:
        lines.append(
            f"{a.bred}WARN{a.rst}  {a.red}{_truncate_clean(sample.gpu_error, max(20, cols - 6))}{a.rst}"
        )

    if show_glyco_queue and sample.work_queue:
        wq = sample.work_queue
        q_run = int(wq.get("running") or 0)
        q_pend = int(wq.get("pending") or 0)
        q_done = int(wq.get("done") or 0)
        q_fail = int(wq.get("failed") or 0)
        pend_col = a.bylw if q_pend > 0 else a.gray
        fail_col = a.bred if q_fail > 0 else a.gray
        nxt = wq.get("next_pending_job_id")
        nxt_str = ""
        if isinstance(nxt, str) and nxt.strip():
            clean_nxt = re.sub(r"^md_", "", nxt.strip())
            clean_nxt = re.sub(r"_n624_a3g3f_\d+ns(?:_ext)?$", "", clean_nxt)
            nxt_str = f"  |  next: {a.cyn}{_truncate_clean(clean_nxt, max(16, cols - 72))}{a.rst}"
        lines.append(
            f"{a.b}QUEUE (glyco_binders){a.rst}  run:{a.grn}{q_run}{a.rst}  pend:{pend_col}{q_pend}{a.rst}  "
            f"done:{a.cyn}{q_done}{a.rst}  fail:{fail_col}{q_fail}{a.rst}{nxt_str}"
        )

    compact = cols < 102
    bar_w = 4 if compact else 6
    gpu_id_w = 4
    st_w = 4
    gpu_col_w = bar_w + 7
    vram_w = 11 if compact else 13
    vram_col_w = bar_w + 2 + vram_w
    temp_w = 4
    tool_w = 9
    prog_w = 13 if compact else 15
    pid_w = 7

    fixed_w = (
        gpu_id_w + 1
        + st_w + 1
        + gpu_col_w + 1
        + vram_col_w + 1
        + temp_w + 1
        + tool_w + 1
        + prog_w + 1
        + pid_w + 1
    )
    task_max = max(14, cols - fixed_w)

    hdr = (
        f"{a.gray}"
        f"{'GPU':<{gpu_id_w}} {'ST':<{st_w}} "
        f"{'GPU%':<{gpu_col_w}} {'VRAM%':<{vram_col_w}} "
        f"{'TEMP':<{temp_w}} {'TOOL':<{tool_w}} {'PROG/ETA':<{prog_w}} {'PID':<{pid_w}} TASK"
        f"{a.rst}"
    )
    lines.append(hdr)

    jobs_by_gpu: dict[int, list[HostJobInfo]] = {}
    foreign_by_gpu: dict[int, list[HostJobInfo]] = {}
    cpu_jobs: list[HostJobInfo] = []
    for j in own_jobs:
        if j.gpu_index is not None:
            jobs_by_gpu.setdefault(j.gpu_index, []).append(j)
        else:
            if "run_work_queue.py" in j.args and sample.work_queue is not None:
                continue
            cpu_jobs.append(j)
    for fj in foreign_jobs:
        if fj.gpu_index is not None:
            foreign_by_gpu.setdefault(fj.gpu_index, []).append(fj)

    if not sample.gpus:
        lines.append(f"{a.gray}(no GPUs reported){a.rst}")
    else:
        for g in sample.gpus:
            g_label = f"gpu{g.index}"
            g_own = jobs_by_gpu.get(g.index, [])
            g_for = foreign_by_gpu.get(g.index, [])
            g_pct = g.util_pct

            if g_own:
                st_str, st_col, gpu_col = "RUN", a.bgrn, a.bwht
            elif g_for:
                st_str, st_col, gpu_col = "FRGN", a.bred, a.ylw
            elif g_pct is not None and g_pct >= 5.0:
                st_str, st_col, gpu_col = "RUN", a.bgrn, a.bwht
            else:
                st_str, st_col, gpu_col = "IDLE", a.bylw, a.ylw

            if g_pct is None:
                gpu_cell = f"{render_bar(None, bar_w, a.gray, a)} {a.gray}{'n/a':>4}{a.rst}"
            else:
                g_col = a.gray if g_pct == 0 else (a.bgrn if g_pct >= 70 else a.ylw)
                gpu_cell = f"{render_bar(g_pct, bar_w, g_col, a)} {g_col}{g_pct:3.0f}%{a.rst}"

            if g.mem_used_mib is None or g.mem_total_mib is None or g.mem_total_mib <= 0:
                vram_cell = f"{render_bar(None, bar_w, a.gray, a)} {a.gray}{'n/a':<{vram_w}}{a.rst}"
            else:
                v_pct = (g.mem_used_mib * 100.0) / g.mem_total_mib
                v_col = a.red if v_pct >= 90 else a.cyn
                used_g = g.mem_used_mib / 1024.0
                tot_g = g.mem_total_mib / 1024.0
                v_txt = (
                    f"{v_pct:3.0f}% {used_g:.0f}/{tot_g:.0f}G"
                    if compact
                    else f"{v_pct:3.0f}% {used_g:.1f}/{tot_g:.0f}G"
                )
                vram_cell = f"{render_bar(v_pct, bar_w, v_col, a)} {v_col}{v_txt:<{vram_w}}{a.rst}"

            if g.temp_c is not None:
                t_col = a.red if g.temp_c >= 82 else (a.ylw if g.temp_c >= 72 else a.gray)
                temp_cell = f"{t_col}{g.temp_c:>3.0f}C{a.rst}"
            else:
                temp_cell = f"{a.gray}{'n/a':>4}{a.rst}"

            if g_own:
                primary = g_own[0]
                tool_str, task_str = _format_host_job_tool_and_task(primary, task_max)
                prog_str, has_eta = _format_host_prog_eta(primary)
                pid_str = str(primary.pid)
                task_col = a.bwht
                prog_col = a.ylw if has_eta else a.gray
            elif g_for:
                primary = g_for[0]
                tool_str, task_str = _format_host_job_tool_and_task(primary, task_max)
                prog_str = primary.etime.strip() or "-"
                pid_str = str(primary.pid)
                task_col = a.red
                prog_col = a.gray
            else:
                tool_str, prog_str, pid_str, task_str = "-", "-", "-", "Idle"
                task_col = a.gray
                prog_col = a.gray

            lines.append(
                f"{gpu_col}{g_label:<{gpu_id_w}}{a.rst} "
                f"{st_col}{st_str:<{st_w}}{a.rst} "
                f"{gpu_cell} {vram_cell} {temp_cell} "
                f"{a.cyn}{tool_str:<{tool_w}}{a.rst} "
                f"{prog_col}{prog_str:<{prog_w}}{a.rst} "
                f"{a.gray}{pid_str:<{pid_w}}{a.rst} "
                f"{task_col}{task_str}{a.rst}"
            )

            for extra in g_own[1:]:
                e_tool, e_task = _format_host_job_tool_and_task(extra, task_max)
                e_prog, e_eta = _format_host_prog_eta(extra)
                e_prog_col = a.ylw if e_eta else a.gray
                pad = " " * (gpu_id_w + 1 + st_w + 1 + gpu_col_w + 1 + vram_col_w + 1 + temp_w + 1)
                lines.append(
                    f"{pad}"
                    f"{a.cyn}{e_tool:<{tool_w}}{a.rst} "
                    f"{e_prog_col}{e_prog:<{prog_w}}{a.rst} "
                    f"{a.gray}{str(extra.pid):<{pid_w}}{a.rst} "
                    f"{a.bwht}{e_task}{a.rst}"
                )

    if foreign_jobs:
        parts = []
        for fj in foreign_jobs:
            g_tag = f"g{fj.gpu_index}" if fj.gpu_index is not None else "g?"
            v_tag = f" {(fj.vram_mib / 1024.0):.1f}G" if fj.vram_mib else ""
            parts.append(f"{g_tag}:{fj.args}({fj.user}{v_tag})")
        f_txt = _truncate_clean(", ".join(parts), max(20, cols - 11))
        lines.append(f"  {a.red}+foreign:{a.rst} {a.gray}{f_txt}{a.rst}")

    if cpu_jobs:
        parts = []
        for cj in cpu_jobs[:3]:
            c_tool, c_task = _format_host_job_tool_and_task(cj, 34)
            parts.append(f"{c_tool}:{c_task} (pid {cj.pid}, {cj.etime})")
        if len(cpu_jobs) > 3:
            parts.append(f"+{len(cpu_jobs) - 3} more")
        c_txt = _truncate_clean("; ".join(parts), max(20, cols - 7))
        lines.append(f"  {a.gray}cpu: {c_txt}{a.rst}")

    return lines


def _read_local_mtgase_queue() -> dict[str, Any] | None:
    """Read local mTGase queue manifests on <WORKSTATION> if present."""
    candidates = [
        Path("<HOME>/protein-design/mTGase/queue"),
        Path("<DATA_ROOT>/mTGase/queue"),
    ]
    q_root = next((p for p in candidates if p.is_dir()), None)
    if q_root is None:
        return None

    def _safe_load(path: Path) -> dict[str, Any]:
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
            return obj if isinstance(obj, dict) else {}
        except Exception:
            return {}

    sub: dict[str, list[Path]] = {}
    for k in ("running", "pending", "done", "failed"):
        d = q_root / k
        if d.is_dir():
            sub[k] = sorted(p for p in d.glob("*.json") if not p.name.startswith("."))
        else:
            sub[k] = []

    running_items: list[dict[str, Any]] = []
    for fpath in sub["running"]:
        d = _safe_load(fpath)
        running_items.append(
            {
                "job_id": str(d.get("job_id") or fpath.stem),
                "human_label": d.get("human_label"),
                "tool_label": d.get("tool_label"),
                "gpu_ids": d.get("gpu_ids") or [],
                "progress_pct": d.get("progress_pct"),
                "eta_secs": d.get("eta_secs"),
                "eta_mins": d.get("eta_mins"),
                "started_at": d.get("started_at"),
                "started_epoch": d.get("started_epoch"),
            }
        )

    pending_raw: list[tuple[tuple[int, float, str], dict[str, Any], Path]] = []
    for fpath in sub["pending"]:
        d = _safe_load(fpath)
        try:
            prio = int(d.get("priority", 0))
        except Exception:
            prio = 0
        try:
            mt = fpath.stat().st_mtime
        except OSError:
            mt = 0.0
        pending_raw.append(((-prio, mt, fpath.name), d, fpath))
    pending_raw.sort(key=lambda x: x[0])

    pending_items: list[dict[str, Any]] = []
    for _, d, fpath in pending_raw[:8]:
        try:
            prio = int(d.get("priority", 0))
        except Exception:
            prio = 0
        try:
            gpus_req = int(d.get("gpus", 1))
        except Exception:
            gpus_req = 1
        pending_items.append(
            {
                "job_id": str(d.get("job_id") or fpath.stem),
                "human_label": d.get("human_label"),
                "tool_label": d.get("tool_label"),
                "priority": prio,
                "gpus": gpus_req,
            }
        )

    return {
        "queue_dir": str(q_root),
        "running_count": len(sub["running"]),
        "pending_count": len(sub["pending"]),
        "done_count": len(sub["done"]),
        "failed_count": len(sub["failed"]),
        "running": running_items,
        "pending": pending_items,
    }


def _priority_score_value(d: dict[str, Any]) -> int:
    ps = d.get("priority_score")
    if isinstance(ps, (int, float)):
        return int(ps)
    prio = d.get("priority")
    if isinstance(prio, (int, float)):
        return int(prio)
    if isinstance(prio, str):
        mapping = {"high": 300, "normal": 200, "backfill": 100}
        low = prio.strip().lower()
        if low in mapping:
            return mapping[low]
        if low.isdigit():
            return int(low)
    return 0


def _read_local_peptide_tag_queue(hub_root: Path = HUB_ROOT) -> dict[str, Any] | None:
    """Read `peptide_tag/runs/colab_md_queue` live manifests and pool status."""
    candidates = [
        Path.cwd() / "runs" / "colab_md_queue",
        hub_root / "peptide_tag" / "runs" / "colab_md_queue",
    ]
    q_root = next((p for p in candidates if p.is_dir()), None)
    if q_root is None:
        return None

    sub: dict[str, list[Path]] = {}
    for k in ("running", "pending", "done", "failed"):
        d = q_root / k
        if d.is_dir():
            sub[k] = sorted(p for p in d.glob("*.json") if not p.name.startswith("."))
        else:
            sub[k] = []

    running_items: list[dict[str, Any]] = []
    for fpath in sub["running"]:
        d = read_json_safe(fpath) or {}
        running_items.append(
            {
                "job_id": str(d.get("job_id") or fpath.stem),
                "human_label": d.get("human_label"),
                "tool_label": d.get("tool_label") or d.get("job_type"),
                "duration_ns": d.get("duration_ns"),
                "started_utc": d.get("started_utc"),
            }
        )

    pending_raw: list[tuple[tuple[int, float, str], dict[str, Any], Path]] = []
    for fpath in sub["pending"]:
        d = read_json_safe(fpath) or {}
        score = _priority_score_value(d)
        try:
            mt = fpath.stat().st_mtime
        except OSError:
            mt = 0.0
        pending_raw.append(((-score, mt, fpath.name), d, fpath))
    pending_raw.sort(key=lambda x: x[0])

    pending_items: list[dict[str, Any]] = []
    for _, d, fpath in pending_raw[:8]:
        pending_items.append(
            {
                "job_id": str(d.get("job_id") or fpath.stem),
                "human_label": d.get("human_label"),
                "tool_label": d.get("tool_label") or d.get("job_type"),
                "priority": d.get("priority"),
                "priority_score": _priority_score_value(d),
                "duration_ns": d.get("duration_ns"),
            }
        )

    pool_st = read_json_safe(q_root / "pool_status.json") or {}
    return {
        "queue_dir": str(q_root),
        "running_count": len(sub["running"]),
        "pending_count": len(sub["pending"]),
        "done_count": len(sub["done"]),
        "failed_count": len(sub["failed"]),
        "running": running_items,
        "pending": pending_items,
        "daemon_pid": pool_st.get("daemon_pid"),
        "last_alloc_error": pool_st.get("last_alloc_error"),
    }


def render_peptide_tag_queue_section(
    *,
    host_telemetry: dict[str, HostTelemetrySample] | None,
    cols: int,
    a: Ansi,
) -> list[str]:
    """Render concise `peptide_tag QUEUE` section (Colab MD queue + live host chains)."""
    local_q = _read_local_peptide_tag_queue()
    host_chains: list[tuple[str, dict[str, Any]]] = []
    if host_telemetry:
        for host_key in ("work", "cloud", "cloud2"):
            sample = host_telemetry.get(host_key)
            if sample is not None and sample.ok:
                for ch in sample.peptide_tag_chains:
                    host_chains.append((host_key, ch))

    if local_q is None and not host_chains:
        return [
            f"{a.bcyn}peptide_tag QUEUE{a.rst}  "
            f"{a.gray}(no queue dir found at peptide_tag/runs/colab_md_queue){a.rst}"
        ]

    tot_run = int(local_q.get("running_count") or 0) if local_q else 0
    tot_pend = int(local_q.get("pending_count") or 0) if local_q else 0
    tot_done = int(local_q.get("done_count") or 0) if local_q else 0
    tot_fail = int(local_q.get("failed_count") or 0) if local_q else 0

    run_col = a.bgrn if tot_run > 0 else a.gray
    pend_col = a.bylw if tot_pend > 0 else a.gray
    fail_col = a.bred if tot_fail > 0 else a.gray

    meta_parts: list[str] = []
    if local_q:
        dpid = local_q.get("daemon_pid")
        if isinstance(dpid, int):
            d_alive = _pid_alive(dpid)
            meta_parts.append(
                f"daemon:{a.grn}{dpid}{a.rst}" if d_alive else f"daemon:{a.bred}{dpid}(DEAD){a.rst}"
            )
        alloc_err = str(local_q.get("last_alloc_error") or "").strip()
        if alloc_err and (tot_pend > 0 or (isinstance(dpid, int) and _pid_alive(dpid))):
            meta_parts.append(f"{a.ylw}{alloc_err}{a.rst}")
    if host_chains:
        meta_parts.append(f"chains:{a.cyn}{len(host_chains)}{a.rst}")
    meta_suffix = f"  |  {' '.join(meta_parts)}" if meta_parts else ""

    lines: list[str] = [
        f"{a.bcyn}peptide_tag QUEUE{a.rst} {a.gray}[colab_md_queue]{a.rst}  "
        f"run:{run_col}{tot_run}{a.rst}  pend:{pend_col}{tot_pend}{a.rst}  "
        f"done:{a.cyn}{tot_done}{a.rst}  fail:{fail_col}{tot_fail}{a.rst}{meta_suffix}"
    ]

    if local_q:
        for item in local_q.get("running") or []:
            jid = str(item.get("human_label") or item.get("job_id") or "?")
            ns = item.get("duration_ns")
            tool = item.get("tool_label")
            extra_parts = [p for p in (str(tool) if tool else "", f"{ns:g}ns" if isinstance(ns, (int, float)) else "") if p]
            extra = f" ({', '.join(extra_parts)})" if extra_parts else ""
            lbl = _truncate_clean(f"{jid}{extra}", max(20, cols - 20))
            lines.append(f"  {a.bgrn}RUN {a.rst} {a.gray}[colab]{a.rst} {a.bwht}{lbl}{a.rst}")

        shown_pend = 0
        for item in local_q.get("pending") or []:
            if shown_pend >= 5:
                break
            shown_pend += 1
            jid = str(item.get("human_label") or item.get("job_id") or "?")
            tool = item.get("tool_label")
            prio = item.get("priority")
            pscore = item.get("priority_score")
            ns = item.get("duration_ns")
            meta = ["colab"]
            if prio:
                meta.append(str(prio))
            elif pscore:
                meta.append(f"p{pscore}")
            if tool:
                meta.append(str(tool))
            if isinstance(ns, (int, float)):
                meta.append(f"{ns:g}ns")
            lbl = _truncate_clean(jid, max(20, cols - 28))
            lines.append(
                f"  {a.bylw}NEXT #{shown_pend}{a.rst} {a.gray}[{', '.join(meta)}]{a.rst} {lbl}"
            )
        if tot_pend > shown_pend:
            lines.append(f"  {a.gray}... +{tot_pend - shown_pend} more pending Colab task(s){a.rst}")

    for host_name, ch in host_chains:
        pid = ch.get("pid")
        wpid = ch.get("wait_pid")
        etime = ch.get("etime") or "-"
        label = str(ch.get("label") or "chain")
        after_txt = f" after:{wpid}" if wpid else ""
        lbl = _truncate_clean(label, max(20, cols - 34))
        lines.append(
            f"  {a.cyn}WAIT{a.rst} {a.gray}[{host_name}:{pid}{after_txt}, {etime}]{a.rst} {lbl}"
        )

    if tot_run == 0 and tot_pend == 0 and not host_chains:
        lines.append(f"  {a.gray}(queue empty — no queued tasks pending){a.rst}")

    return lines


def render_mtgase_queue_section(
    *,
    host_telemetry: dict[str, HostTelemetrySample] | None,
    cols: int,
    a: Ansi,
    only_if_nonempty: bool = False,
) -> list[str]:
    """Render concise mTGase Queue (Running / Pending) block from cloud/work/local."""
    sources: list[tuple[str, dict[str, Any]]] = []
    if host_telemetry:
        for host_key in ("cloud", "work"):
            sample = host_telemetry.get(host_key)
            if sample is not None and sample.ok and isinstance(sample.mtgase_queue, dict):
                sources.append((host_key, sample.mtgase_queue))
    local_q = _read_local_mtgase_queue()
    if local_q is not None:
        sources.append(("<WORKSTATION>", local_q))

    if not sources:
        if only_if_nonempty:
            return []
        return [
            f"{a.bcyn}mTGase QUEUE (Running / Pending){a.rst}  "
            f"{a.gray}(no queue dir found at <DATA_ROOT>/mTGase/queue){a.rst}"
        ]

    tot_run = sum(int(q.get("running_count") or 0) for _, q in sources)
    tot_pend = sum(int(q.get("pending_count") or 0) for _, q in sources)
    if only_if_nonempty and (tot_run + tot_pend) == 0:
        return []
    tot_done = sum(int(q.get("done_count") or 0) for _, q in sources)
    tot_fail = sum(int(q.get("failed_count") or 0) for _, q in sources)

    run_col = a.bgrn if tot_run > 0 else a.gray
    pend_col = a.bylw if tot_pend > 0 else a.gray
    fail_col = a.bred if tot_fail > 0 else a.gray
    src_tags = ",".join(name for name, _ in sources)
    lines: list[str] = [
        f"{a.bcyn}mTGase QUEUE (Running / Pending){a.rst} {a.gray}[{src_tags}]{a.rst}  "
        f"run:{run_col}{tot_run}{a.rst}  pend:{pend_col}{tot_pend}{a.rst}  "
        f"done:{a.cyn}{tot_done}{a.rst}  fail:{fail_col}{tot_fail}{a.rst}"
    ]

    for host_name, q in sources:
        for item in q.get("running") or []:
            jid = str(item.get("human_label") or item.get("job_id") or "?")
            gpu_ids = item.get("gpu_ids") or []
            gpu_txt = f"gpu{','.join(str(g) for g in gpu_ids)}" if gpu_ids else "gpu?"
            prog_parts: list[str] = []
            pct = _as_float(item.get("progress_pct"))
            if pct is not None:
                prog_parts.append(f"{pct:.0f}%")
            eta_s = _as_float(item.get("eta_secs"))
            if eta_s is None:
                eta_m = _as_float(item.get("eta_mins"))
                if eta_m is not None:
                    eta_s = eta_m * 60.0
            if eta_s is not None:
                prog_parts.append(f"ETA {format_duration(eta_s)}")
            prog_txt = f" ({', '.join(prog_parts)})" if prog_parts else ""
            lbl = _truncate_clean(f"{jid}{prog_txt}", max(20, cols - 22))
            lines.append(
                f"  {a.bgrn}RUN {a.rst} {a.gray}[{host_name}:{gpu_txt}]{a.rst} {a.bwht}{lbl}{a.rst}"
            )

    shown_pend = 0
    for host_name, q in sources:
        for item in q.get("pending") or []:
            if shown_pend >= 5:
                break
            shown_pend += 1
            jid = str(item.get("human_label") or item.get("job_id") or "?")
            prio = item.get("priority", 0)
            gpus_req = item.get("gpus", 1)
            tool = item.get("tool_label")
            meta = f"{host_name}, {gpus_req}g"
            if prio:
                meta += f", p{prio}"
            if tool:
                meta += f", {tool}"
            lbl = _truncate_clean(jid, max(20, cols - 28))
            lines.append(
                f"  {a.bylw}NEXT #{shown_pend}{a.rst} {a.gray}[{meta}]{a.rst} {a.rst}{lbl}{a.rst}"
            )

    if tot_pend > shown_pend:
        lines.append(f"  {a.gray}... +{tot_pend - shown_pend} more pending task(s){a.rst}")
    elif tot_run == 0 and tot_pend == 0:
        lines.append(f"  {a.gray}(queue empty — no queued tasks pending){a.rst}")

    return lines


def _effective_slot_state(sl: dict[str, Any], sample: TelemetrySample | None) -> str:
    if not sl.get("_from_colab_cli"):
        return str(sl.get("state") or "?").upper()
    if sample is not None and sample.ok:
        if sample.vm_state:
            return sample.vm_state.upper()
        if sample.job_id:
            return "RUNNING"
        if sample.gpu_pct is not None:
            return "RUNNING" if sample.gpu_pct > 5.0 else "IDLE"
    return str(sl.get("state") or "ACTIVE").upper()


def _format_colab_slot_task(
    sl: dict[str, Any],
    sample: TelemetrySample | None,
    job_id: str | None,
    job_data: dict[str, Any] | None,
    raw_state: str,
    task_max: int,
) -> str:
    proj = (sample.project if sample and sample.ok else "") or str(sl.get("project") or "")
    manifest = sample.manifest if sample and sample.ok else ""
    mf_short = manifest[:-5] if manifest.endswith(".json") else manifest
    prog = ""
    if sample and sample.ok and sample.done_jobs is not None and sample.total_jobs:
        prog = f" {sample.done_jobs}/{sample.total_jobs}"

    ctx = f"{proj}/{mf_short}" if (proj and mf_short) else (proj or mf_short)
    ctx_full = f"{ctx}{prog}".strip()

    if job_id:
        desc = format_task_description(str(job_id), job_data, max_len=task_max)
        if ctx_full and len(ctx_full) + 14 <= task_max:
            return _truncate_clean(f"[{ctx_full}] {desc}", task_max)
        if mf_short and len(mf_short) + len(prog) + 14 <= task_max:
            return _truncate_clean(f"[{mf_short}{prog}] {desc}", task_max)
        return desc
    if raw_state == "IDLE":
        base = "Waiting for next job"
        return _truncate_clean(f"[{ctx_full}] {base}", task_max) if ctx_full else base
    shape = str(sl.get("machine_shape") or "").strip()
    detail = f"colab-cli ({shape})" if shape else "colab-cli"
    return _truncate_clean(f"[{ctx_full}] {detail}" if ctx_full else detail, task_max)


def _resolve_default_shared_gpu_queue(
    fleet_config: Path = DEFAULT_FLEET_CONFIG,
) -> Path:
    """Resolve the live global shared GPU queue dir from fleet_config.json."""
    cfg = read_json_safe(fleet_config)
    if isinstance(cfg, dict):
        raw = cfg.get("queue_dir")
        if isinstance(raw, str) and raw.strip():
            return Path(raw.strip()).expanduser()
    return DEFAULT_SHARED_GPU_QUEUE


def _short_home_path(path: Path) -> str:
    """Render path using ~ prefix when under the current user's home directory."""
    try:
        rel = path.resolve().relative_to(Path.home().resolve())
        return f"~/{rel}"
    except Exception:
        return str(path)


def _format_vram_short(vram_mib: Any) -> str:
    val = _as_float(vram_mib)
    if val is None or val <= 0:
        return "-"
    if val >= 1024.0:
        gb = val / 1024.0
        return f"{gb:.0f}G" if abs(gb - round(gb)) < 0.05 else f"{gb:.1f}G"
    return f"{int(round(val))}M"


def _format_allowed_hosts(job: dict[str, Any]) -> str:
    hosts = job.get("allowed_hosts")
    if isinstance(hosts, list) and hosts:
        return ",".join(str(h) for h in hosts)
    if isinstance(hosts, str) and hosts.strip():
        return hosts.strip()
    by_host = job.get("command_by_host")
    if isinstance(by_host, dict) and by_host:
        keys = [str(k) for k in by_host.keys() if str(k) != "default"]
        if keys:
            return ",".join(keys)
    if isinstance(job.get("colab_spec"), dict) and not job.get("command"):
        return "colab"
    return "any"


def _discover_extra_gpu_queue_dirs(
    primary_dir: Path,
    *,
    project: str | None = None,
    all_queues: bool = False,
    hub_root: Path = HUB_ROOT,
) -> list[Path]:
    """Find project-local runs/gpu_queue dirs distinct from the global queue dir."""
    try:
        primary_resolved = primary_dir.resolve()
    except OSError:
        primary_resolved = primary_dir
    cands: list[Path] = []
    if all_queues:
        try:
            for p in sorted(hub_root.glob("*/runs/gpu_queue")):
                if p.is_dir():
                    cands.append(p)
        except OSError:
            pass
    elif project:
        cand = hub_root / project / "runs" / "gpu_queue"
        if cand.is_dir():
            cands.append(cand)
    out: list[Path] = []
    seen: set[Path] = {primary_resolved}
    for c in cands:
        try:
            cr = c.resolve()
        except OSError:
            cr = c
        if cr in seen:
            continue
        seen.add(cr)
        out.append(c)
    return out


def read_shared_gpu_queue(
    queue_dir: Path | None = None,
    *,
    extra_dirs: tuple[Path, ...] = (),
    project: str | None = None,
    all_queues: bool = False,
    include_extra: bool = True,
    max_pending: int = 3,
) -> dict[str, Any]:
    """Read the live shared GPU fleet queue (running + top-N pending, deduplicated).

    Pending jobs are ordered by `(priority, mtime, job_id)` ascending, matching
    `gpu_fleet_queue.py`'s priority convention (lower integer = higher priority,
    default 100).
    """
    primary = Path(queue_dir).expanduser() if queue_dir is not None else _resolve_default_shared_gpu_queue()
    scan_dirs: list[tuple[str, Path]] = [("global", primary)]
    if include_extra:
        discovered = list(extra_dirs) if extra_dirs else _discover_extra_gpu_queue_dirs(
            primary, project=project, all_queues=all_queues
        )
        seen_resolved: set[Path] = set()
        try:
            seen_resolved.add(primary.resolve())
        except OSError:
            seen_resolved.add(primary)
        for ed in discovered:
            ep = Path(ed).expanduser()
            try:
                er = ep.resolve()
            except OSError:
                er = ep
            if er in seen_resolved:
                continue
            seen_resolved.add(er)
            tag = ep.parent.parent.name if ep.parent.name == "runs" else ep.name
            scan_dirs.append((tag, ep))

    exists = primary.is_dir() or any(d.is_dir() for _, d in scan_dirs[1:])
    buckets: dict[str, dict[str, tuple[float, str, dict[str, Any]]]] = {
        "running": {},
        "pending": {},
        "done": {},
        "failed": {},
    }
    claimed_job_ids: set[str] = set()
    extra_nonempty: list[str] = []

    for src_tag, qroot in scan_dirs:
        if not qroot.is_dir():
            continue
        src_count = 0
        for bucket in ("running", "pending", "done", "failed"):
            bdir = qroot / bucket
            if not bdir.is_dir():
                continue
            try:
                entries = sorted(p for p in bdir.glob("*.json") if not p.name.startswith("."))
            except OSError:
                continue
            for fpath in entries:
                src_count += 1
                data = read_json_safe(fpath) or {}
                jid = str(data.get("job_id") or fpath.stem).strip() or fpath.stem
                if bucket == "running":
                    if jid in buckets["running"]:
                        continue
                    buckets["running"][jid] = (0.0, src_tag, data)
                    claimed_job_ids.add(jid)
                elif bucket == "pending":
                    if jid in claimed_job_ids or jid in buckets["pending"]:
                        continue
                    try:
                        mt = fpath.stat().st_mtime
                    except OSError:
                        mt = 0.0
                    buckets["pending"][jid] = (mt, src_tag, data)
                    claimed_job_ids.add(jid)
                else:
                    if jid in buckets[bucket]:
                        continue
                    buckets[bucket][jid] = (0.0, src_tag, data)
        if src_tag != "global" and src_count > 0:
            extra_nonempty.append(src_tag)

    running_items: list[dict[str, Any]] = []
    for jid in sorted(buckets["running"].keys()):
        _, src_tag, data = buckets["running"][jid]
        prio = _as_int(data.get("priority"))
        if prio is None:
            prio = 100
        host = str(data.get("claimed_host") or "?")
        gpu = data.get("claimed_gpu")
        gpu_txt = f"{host}:gpu{gpu}" if (gpu is not None and str(gpu).isdigit()) else (f"{host}:{gpu}" if gpu is not None else host)
        running_items.append({
            "job_id": jid,
            "priority": prio,
            "project": str(data.get("project") or ""),
            "target": gpu_txt,
            "est_vram_mib": data.get("estimated_vram_mib") or data.get("min_free_mib") or 0,
            "status": str(data.get("status") or "running"),
            "job_type": str(data.get("job_type") or ""),
            "shared_gpu": bool(data.get("shared_gpu", False)),
            "source": src_tag,
        })

    pending_sortable: list[tuple[tuple[int, float, str], dict[str, Any]]] = []
    for jid, (mt, src_tag, data) in buckets["pending"].items():
        prio = _as_int(data.get("priority"))
        if prio is None:
            prio = 100
        pending_sortable.append((
            (prio, mt, jid),
            {
                "job_id": jid,
                "priority": prio,
                "project": str(data.get("project") or ""),
                "allowed_hosts": _format_allowed_hosts(data),
                "est_vram_mib": data.get("estimated_vram_mib") or data.get("min_free_mib") or 0,
                "status": str(data.get("status") or "pending"),
                "job_type": str(data.get("job_type") or ""),
                "source": src_tag,
            },
        ))
    pending_sortable.sort(key=lambda item: item[0])
    pending_items = [item[1] for item in pending_sortable[: max(0, max_pending)]]

    return {
        "primary_dir": str(primary),
        "primary_display": _short_home_path(primary),
        "checked_dirs": [str(d) for _, d in scan_dirs],
        "extra_nonempty_dirs": extra_nonempty,
        "exists": exists,
        "running_count": len(buckets["running"]),
        "pending_count": len(buckets["pending"]),
        "done_count": len(buckets["done"]),
        "failed_count": len(buckets["failed"]),
        "running": running_items,
        "pending": pending_items,
        "max_pending": max_pending,
    }


def render_shared_gpu_queue_section(
    queue_data: dict[str, Any] | None = None,
    *,
    queue_dir: Path | None = None,
    extra_dirs: tuple[Path, ...] = (),
    project: str | None = None,
    cols: int = 110,
    a: Ansi | None = None,
    max_pending: int = 3,
) -> list[str]:
    """Render compact SHARED GPU QUEUE summary (running + top-3 pending + footer)."""
    ansi = a if a is not None else Ansi(False)
    data = queue_data if queue_data is not None else read_shared_gpu_queue(
        queue_dir=queue_dir,
        extra_dirs=extra_dirs,
        project=project,
        max_pending=max_pending,
    )
    run_n = int(data.get("running_count") or 0)
    pend_n = int(data.get("pending_count") or 0)
    done_n = int(data.get("done_count") or 0)
    fail_n = int(data.get("failed_count") or 0)
    loc = str(data.get("primary_display") or data.get("primary_dir") or "~/.gemini/state/gpu_queue")
    extra_tags = list(data.get("extra_nonempty_dirs") or [])
    src_note = f"{loc}, +{','.join(extra_tags)}" if extra_tags else loc

    run_col = ansi.bgrn if run_n > 0 else ansi.gray
    pend_col = ansi.bylw if pend_n > 0 else ansi.gray
    fail_col = ansi.bred if fail_n > 0 else ansi.gray

    lines: list[str] = [
        f"{ansi.bcyn}SHARED GPU QUEUE{ansi.rst}  "
        f"run:{run_col}{run_n}{ansi.rst}  "
        f"pend:{pend_col}{pend_n}{ansi.rst}  "
        f"done:{ansi.cyn}{done_n}{ansi.rst}  "
        f"fail:{fail_col}{fail_n}{ansi.rst}  "
        f"{ansi.gray}[{src_note}]{ansi.rst}"
    ]

    if not data.get("exists", True):
        lines.append(f"  {ansi.gray}Queue: 0 jobs queued (queue dir missing){ansi.rst}")
        return lines

    for item in data.get("running") or []:
        jid = str(item.get("job_id") or "?")
        pri = int(item.get("priority", 100))
        target = str(item.get("target") or "?")
        vram = _format_vram_short(item.get("est_vram_mib"))
        st = str(item.get("status") or "running")
        if item.get("shared_gpu"):
            st = f"{st},shared"
        proj = str(item.get("project") or "")
        st_txt = f"{proj}, {st}" if proj else st
        row_txt = _truncate_clean(
            f"[p{pri}] {jid} -> {target} / {vram} ({st_txt})",
            max(30, cols - 8),
        )
        lines.append(f"  {ansi.bgrn}RUN{ansi.rst}  {ansi.bwht}{row_txt}{ansi.rst}")

    pending_items = list(data.get("pending") or [])[:max_pending]
    for idx, item in enumerate(pending_items, start=1):
        jid = str(item.get("job_id") or "?")
        pri = int(item.get("priority", 100))
        hosts = str(item.get("allowed_hosts") or "any")
        vram = _format_vram_short(item.get("est_vram_mib"))
        st = str(item.get("status") or "pending")
        row_txt = _truncate_clean(
            f"[p{pri}] {jid} -> {hosts} / {vram} ({st})",
            max(30, cols - 6),
        )
        lines.append(f"  {ansi.bylw}#{idx}{ansi.rst} {row_txt}")

    if pend_n == 0:
        lines.append(f"  {ansi.gray}Queue: 0 jobs queued{ansi.rst}")
    elif pend_n > len(pending_items):
        more = pend_n - len(pending_items)
        lines.append(
            f"  {ansi.gray}Queue: {pend_n} jobs queued (showing top {len(pending_items)}; +{more} more){ansi.rst}"
        )
    else:
        job_word = "job" if pend_n == 1 else "jobs"
        lines.append(f"  {ansi.gray}Queue: {pend_n} {job_word} queued{ansi.rst}")

    return lines


def _render_project_queues(
    *,
    host_telemetry: dict[str, HostTelemetrySample] | None,
    cols: int,
    a: Ansi,
    project: str | None,
    all_queues: bool,
) -> list[str]:
    """Render strictly project-scoped queue sections (`peptide_tag`, `mTGase`)."""
    lines: list[str] = []
    if project == "peptide_tag" or all_queues:
        lines.extend(
            render_peptide_tag_queue_section(
                host_telemetry=host_telemetry,
                cols=cols,
                a=a,
            )
        )
    show_mtgase_always = (project == "mTGase") or all_queues
    show_mtgase_nonempty = (project is None) and (not all_queues)
    if show_mtgase_always or show_mtgase_nonempty:
        mq_lines = render_mtgase_queue_section(
            host_telemetry=host_telemetry,
            cols=cols,
            a=a,
            only_if_nonempty=show_mtgase_nonempty,
        )
        if mq_lines:
            if lines:
                lines.append("")
            lines.extend(mq_lines)
    return lines


def render_dashboard(
    pool_data: dict[str, Any] | None,
    tpu_data: dict[str, Any] | None,
    telemetry: dict[str, TelemetrySample],
    *,
    host_telemetry: dict[str, HostTelemetrySample] | None = None,
    host_specs: tuple[RemoteHostSpec, ...] = DEFAULT_REMOTE_HOSTS,
    now_utc: datetime | None = None,
    cols: int = 110,
    color: bool = True,
    probe_enabled: bool = True,
    project: str | None = None,
    all_queues: bool = False,
    project_display: str | None = None,
    shared_queue_data: dict[str, Any] | None = None,
) -> list[str]:
    """Render `pd_watch.sh`-style terminal lines for Colab, `work`, and `cloud`."""
    a = Ansi(color)
    now = now_utc or datetime.now(timezone.utc)
    utc_str = now.strftime("%H:%M:%S UTC")
    lines: list[str] = []
    show_glyco_queue = (project == "glyco_binders") or all_queues
    proj_lbl = project_display or (
        f"{project} (all queues)" if (project and all_queues) else ("all" if all_queues else (project or "none"))
    )

    if pool_data is None:
        lines.append(
            f"{a.bcyn}COLAB-WATCH{a.rst}  {a.bwht}{utc_str}{a.rst} | "
            f"{a.bred}NO POOL STATUS{a.rst}"
        )
        if host_telemetry is not None:
            for spec in host_specs:
                lines.append("")
                lines.extend(
                    render_remote_host(
                        spec,
                        host_telemetry.get(spec.name),
                        now_utc=now,
                        cols=cols,
                        a=a,
                        probe_enabled=probe_enabled,
                        show_glyco_queue=show_glyco_queue,
                    )
                )
        if shared_queue_data is not None:
            lines.append("")
            lines.extend(
                render_shared_gpu_queue_section(
                    shared_queue_data,
                    cols=cols,
                    a=a,
                )
            )
        q_lines = _render_project_queues(
            host_telemetry=host_telemetry,
            cols=cols,
            a=a,
            project=project,
            all_queues=all_queues,
        )
        if q_lines:
            lines.append("")
            lines.extend(q_lines)
        lines.append("")
        lines.append(
            f"{a.gray}project: {proj_lbl} | refresh 1s | probe 4s | Ctrl+C to quit{a.rst}"
        )
        return lines

    is_colab_cli_only = pool_data.get("_source") == "colab-cli"
    active_slots = sorted(
        list(pool_data.get("active_slots") or []), key=natural_slot_key
    )
    n_vms = len(active_slots)
    tier_counts: dict[str, int] = {}
    any_running = False
    any_idle = False
    any_active = False
    for sl in active_slots:
        tier = str(sl.get("gpu_tier") or "?")
        tier_counts[tier] = tier_counts.get(tier, 0) + 1
        sess_name = str(sl.get("session_name") or sl.get("slot_name") or "")
        st = _effective_slot_state(sl, telemetry.get(sess_name))
        if st == "RUNNING":
            any_running = True
        elif st == "IDLE":
            any_idle = True
        elif st == "ACTIVE":
            any_active = True

    tier_summary = ", ".join(f"{cnt} {t}" for t, cnt in tier_counts.items()) or "none"
    if any_running:
        overall_state, state_col = "RUNNING", a.bgrn
    elif any_idle:
        overall_state, state_col = "IDLE", a.bylw
    elif any_active or n_vms > 0:
        overall_state, state_col = "ACTIVE", a.cyn
    else:
        overall_state, state_col = "EMPTY", a.gray

    updated_dt = parse_utc_timestamp(pool_data.get("updated_utc"))
    stale_tag = ""
    if updated_dt is not None:
        age_s = int(max(0.0, (now - updated_dt).total_seconds()))
        if age_s > 90:
            stale_tag = f" {a.bylw}(stale {format_duration(age_s)}){a.rst}"

    usage = pool_data.get("colab_usage") or {}
    bal = usage.get("balance_cu")
    rate = pool_data.get("usage_rate_cu_hr", usage.get("usage_rate_cu_hr"))
    burned = pool_data.get("cu_burned_today", usage.get("cu_burned_today"))
    cu_parts: list[str] = []
    if isinstance(bal, (int, float)):
        cu_parts.append(f"CU {bal:.1f}")
    if isinstance(burned, (int, float)):
        cu_parts.append(f"-{burned:.1f}/d")
    if isinstance(rate, (int, float)):
        cu_parts.append(f"{rate:.1f}/hr")
    cu_str = " ".join(cu_parts) if cu_parts else "CU n/a"

    cap_str = ""
    if pool_data.get("at_account_cap") and pool_data.get("detected_account_cap"):
        cap_str = f" {a.ylw}cap:{pool_data['detected_account_cap']}{a.rst}"
    src_str = f" {a.gray}[colab-cli]{a.rst}" if is_colab_cli_only else ""

    vm_word = "VM" if n_vms == 1 else "VMs"
    lines.append(
        f"{a.bcyn}COLAB-WATCH{a.rst}  {a.bwht}{utc_str}{a.rst}{stale_tag} | "
        f"{a.cyn}{n_vms} {vm_word}{a.rst} ({tier_summary}) "
        f"[{state_col}{overall_state}{a.rst}]{cap_str}{src_str} | {a.bwht}{cu_str}{a.rst}"
    )

    # Queue + TPU line
    qc = pool_data.get("queue_counts") or {}
    q_str = ""
    if qc or not is_colab_cli_only:
        q_run = int(qc.get("running", 0) or 0)
        q_pend = int(qc.get("pending", 0) or 0)
        q_done = int(qc.get("done", 0) or 0)
        q_fail = int(qc.get("failed", 0) or 0)
        pbp = qc.get("pending_by_priority") or {}
        p_hi = int(pbp.get("high", 0) or 0)
        p_no = int(pbp.get("normal", 0) or 0)
        p_bk = int(pbp.get("backfill", 0) or 0)

        pend_col = a.bylw if q_pend > 0 else a.gray
        fail_col = a.bred if q_fail > 0 else a.gray
        q_str = (
            f"{a.b}QUEUE{a.rst}  run:{a.grn}{q_run}{a.rst}  "
            f"pend:{pend_col}{q_pend}{a.rst} ({p_hi}H/{p_no}N/{p_bk}B)  "
            f"done:{a.cyn}{q_done}{a.rst}  fail:{fail_col}{q_fail}{a.rst}"
        )

    tpu_str = ""
    tpu_show = bool(tpu_data)
    if tpu_show and is_colab_cli_only and tpu_data is not None:
        t_upd = parse_utc_timestamp(tpu_data.get("updated_utc"))
        t_stale = t_upd is not None and (now - t_upd).total_seconds() > 300.0
        t_dead = ("daemon_pid" in tpu_data) and not _pid_alive(tpu_data.get("daemon_pid"))
        if (t_stale or t_dead) and not tpu_data.get("tpu_live"):
            tpu_show = False
    if tpu_show and tpu_data is not None:
        t_state = str(tpu_data.get("state") or "OFF").upper()
        t_live = bool(tpu_data.get("tpu_live"))
        t_job = tpu_data.get("current_job_id")
        if t_live and t_job:
            t_col = a.bgrn
            t_desc = f"RUN {format_task_description(str(t_job), max_len=24)}"
        elif t_live:
            t_col = a.bylw
            t_desc = t_state
        else:
            t_col = a.gray
            shortage = tpu_data.get("consec_shortage")
            t_desc = f"{t_state}(short×{shortage})" if shortage else t_state
        tpu_sep = "  |  " if q_str else ""
        tpu_str = f"{tpu_sep}{a.b}TPU v6e-1:{a.rst} {t_col}{t_desc}{a.rst}"

    if q_str or tpu_str:
        lines.append(q_str + tpu_str)

    # Adaptive column sizing for 80–120+ cols
    compact = cols < 102
    bar_w = 4 if compact else 6
    disp_slots = [
        _compact_slot_name(str(s.get("slot_name") or s.get("session_name") or "?"), compact)
        for s in active_slots
    ]
    slot_w = max(4 if compact else 10, min(16, max((len(d) for d in disp_slots), default=4)))
    vram_w = 11 if compact else 13
    tool_w = 9
    eta_w = 9

    gpu_col_w = bar_w + 7
    vram_col_w = bar_w + 2 + vram_w
    hdr = (
        f"{a.gray}"
        f"{'SLOT':<{slot_w}} {'TIER':<4} {'ST':<4} "
        f"{'GPU%':<{gpu_col_w}} {'VRAM%':<{vram_col_w}} "
        f"{'TOOL':<{tool_w}} {'ETA':<{eta_w}} TASK"
        f"{a.rst}"
    )
    lines.append(hdr)

    q_dir_raw = pool_data.get("queue_dir")
    queue_dir = Path(q_dir_raw) if isinstance(q_dir_raw, str) and q_dir_raw else None
    fixed_w = slot_w + 1 + 4 + 1 + 4 + 1 + gpu_col_w + 1 + vram_col_w + 1 + tool_w + 1 + eta_w + 1
    task_max = max(18, cols - fixed_w)

    if not active_slots:
        lines.append(f"{a.gray}(no active Colab VMs){a.rst}")
    else:
        for sl in active_slots:
            slot_name = str(sl.get("slot_name") or sl.get("session_name") or "?")
            disp_slot = _compact_slot_name(slot_name, compact)
            sess_name = str(sl.get("session_name") or slot_name)
            tier = str(sl.get("gpu_tier") or "?")[:4]
            sample = telemetry.get(sess_name)
            raw_state = _effective_slot_state(sl, sample)
            st = _short_state(raw_state)

            if raw_state == "RUNNING":
                st_col = a.bgrn
                slot_col = a.bwht
            elif raw_state == "IDLE":
                st_col = a.bylw
                slot_col = a.ylw
            elif raw_state == "ACTIVE":
                st_col = a.cyn
                slot_col = a.bwht
            else:
                st_col = a.cyn
                slot_col = a.cyn

            tier_col = a.bcyn if tier in ("G4", "A100") else (a.cyn if tier == "L4" else a.ylw)

            if not probe_enabled:
                gpu_cell = f"{render_bar(None, bar_w, a.gray, a)} {a.gray}{'off':>4}{a.rst}"
                tot_gib = sl.get("vram_gb")
                tot_txt = f"{tot_gib:4.0f}G" if isinstance(tot_gib, (int, float)) and tot_gib > 0 else "n/a"
                vram_cell = f"{render_bar(None, bar_w, a.gray, a)} {a.gray}{tot_txt:<{vram_w}}{a.rst}"
            elif sample is None:
                gpu_cell = f"{render_bar(None, bar_w, a.gray, a)} {a.gray}{'...':>4}{a.rst}"
                vram_cell = f"{render_bar(None, bar_w, a.gray, a)} {a.gray}{'...':<{vram_w}}{a.rst}"
            elif not sample.ok or sample.gpu_pct is None or sample.vram_pct is None:
                err_lbl = "t/o" if sample.error == "timeout" else "n/a"
                gpu_cell = f"{render_bar(None, bar_w, a.gray, a)} {a.gray}{err_lbl:>4}{a.rst}"
                vram_cell = f"{render_bar(None, bar_w, a.gray, a)} {a.gray}{err_lbl:<{vram_w}}{a.rst}"
            else:
                g_pct = sample.gpu_pct
                g_col = a.gray if g_pct == 0 else (a.bgrn if g_pct >= 70 else a.ylw)
                gpu_cell = f"{render_bar(g_pct, bar_w, g_col, a)} {g_col}{g_pct:3.0f}%{a.rst}"

                v_pct = sample.vram_pct
                v_col = a.red if v_pct >= 90 else a.cyn
                used_g = (sample.vram_used_mib or 0.0) / 1024.0
                tot_g = (sample.vram_total_mib or 0.0) / 1024.0
                if compact:
                    v_txt = f"{v_pct:3.0f}% {used_g:.0f}/{tot_g:.0f}G"
                else:
                    v_txt = f"{v_pct:3.0f}% {used_g:.1f}/{tot_g:.0f}G"
                vram_cell = f"{render_bar(v_pct, bar_w, v_col, a)} {v_col}{v_txt:<{vram_w}}{a.rst}"

            job_id = sl.get("current_job_id")
            job_data = (
                read_json_safe(queue_dir / "running" / f"{job_id}.json")
                if (job_id and queue_dir is not None)
                else None
            )
            if not job_id and sample is not None and sample.ok:
                if sample.job_id:
                    job_id = sample.job_id
                if sample.started_utc or sample.duration_ns or sample.job_type:
                    job_data = {
                        k: v
                        for k, v in {
                            "job_id": job_id,
                            "job_type": sample.job_type,
                            "started_utc": sample.started_utc,
                            "duration_ns": sample.duration_ns,
                        }.items()
                        if v
                    }
            eff_job_type = sl.get("current_job_type") or (
                sample.job_type if (sample is not None and sample.ok and sample.job_type) else None
            )
            tool_str = format_tool_name(eff_job_type, job_data)
            eta_slot = dict(sl, state=raw_state) if raw_state != str(sl.get("state") or "").upper() else sl
            eta_str = format_eta(eta_slot, job_data, now)

            if sl.get("_from_colab_cli") or (sample is not None and sample.ok and (sample.project or sample.manifest)):
                task_str = _format_colab_slot_task(sl, sample, job_id, job_data, raw_state, task_max)
                if job_id:
                    task_col = a.bwht if raw_state == "RUNNING" else a.rst
                elif raw_state == "IDLE":
                    task_col = a.ylw
                else:
                    task_col = a.gray
            elif job_id:
                task_str = format_task_description(str(job_id), job_data, max_len=task_max)
                task_col = a.bwht if raw_state == "RUNNING" else a.rst
            elif raw_state == "IDLE":
                task_str = "Waiting for next job"
                task_col = a.ylw
            else:
                task_str = "-"
                task_col = a.gray

            lines.append(
                f"{slot_col}{disp_slot:<{slot_w}}{a.rst} "
                f"{tier_col}{tier:<4}{a.rst} "
                f"{st_col}{st:<4}{a.rst} "
                f"{gpu_cell} {vram_cell} "
                f"{a.cyn}{tool_str:<{tool_w}}{a.rst} "
                f"{a.ylw if 'left' in eta_str or eta_str == 'finishing' else a.gray}{eta_str:<{eta_w}}{a.rst} "
                f"{task_col}{task_str}{a.rst}"
            )

    if host_telemetry is not None:
        for spec in host_specs:
            lines.append("")
            lines.extend(
                render_remote_host(
                    spec,
                    host_telemetry.get(spec.name),
                    now_utc=now,
                    cols=cols,
                    a=a,
                    probe_enabled=probe_enabled,
                    show_glyco_queue=show_glyco_queue,
                )
            )

    if shared_queue_data is not None:
        lines.append("")
        lines.extend(
            render_shared_gpu_queue_section(
                shared_queue_data,
                cols=cols,
                a=a,
            )
        )
    q_lines = _render_project_queues(
        host_telemetry=host_telemetry,
        cols=cols,
        a=a,
        project=project,
        all_queues=all_queues,
    )
    if q_lines:
        lines.append("")
        lines.extend(q_lines)
    lines.append("")

    # Compact footer
    if is_colab_cli_only:
        lines.append(
            f"{a.gray}colab-cli ({n_vms} active session(s)) | project: {proj_lbl} | refresh 1s | probe 4s | Ctrl+C to quit{a.rst}"
        )
    else:
        daemon_pid = pool_data.get("daemon_pid")
        if isinstance(daemon_pid, int):
            d_alive = _pid_alive(daemon_pid)
            d_status = f"{a.grn}pid:{daemon_pid}{a.rst}" if d_alive else f"{a.bred}pid:{daemon_pid}(DEAD){a.rst}"
        else:
            d_status = f"{a.gray}pid:?{a.rst}"
        lines.append(
            f"{a.gray}pool_daemon {d_status}{a.gray} | project: {proj_lbl} | refresh 1s | probe 4s | Ctrl+C to quit{a.rst}"
        )
    return lines


def _term_cols() -> int:
    env_cols = os.environ.get("COLUMNS", "")
    if env_cols.isdigit() and int(env_cols) >= 40:
        return int(env_cols)
    if sys.stdout.isatty():
        try:
            return max(60, shutil.get_terminal_size((110, 24)).columns)
        except OSError:
            pass
    return 110


def _collect_live_sessions(pool_data: dict[str, Any] | None) -> list[str]:
    if not pool_data:
        return []
    sessions: list[str] = []
    for sl in pool_data.get("active_slots") or []:
        sess = str(sl.get("session_name") or sl.get("slot_name") or "").strip()
        if sess:
            sessions.append(sess)
    return sessions


def _select_host_specs(hosts_arg: str | None) -> tuple[RemoteHostSpec, ...]:
    if not hosts_arg:
        return DEFAULT_REMOTE_HOSTS
    wanted = [h.strip() for h in hosts_arg.split(",") if h.strip()]
    by_name = {h.name: h for h in DEFAULT_REMOTE_HOSTS}
    specs: list[RemoteHostSpec] = []
    for w in wanted:
        if w in by_name:
            specs.append(by_name[w])
        else:
            specs.append(RemoteHostSpec(name=w, label=w.upper(), ssh_alias=w))
    return tuple(specs)


def run_monitor(args: argparse.Namespace) -> int:
    project, all_queues, project_display = resolve_project_scope(
        getattr(args, "project", None),
        getattr(args, "all_queues", False),
    )
    probe_glyco_wq = (project == "glyco_binders") or all_queues
    probe_mtgase_q = (project == "mTGase") or all_queues or (project is None)
    probe_peptide_tag_q = (project == "peptide_tag") or all_queues

    raw_pool_arg = Path(args.pool_status)
    pool_path = discover_pool_status_path(raw_pool_arg, project=project, all_queues=all_queues)
    prefer_colab_when_pool_dead = raw_pool_arg == DEFAULT_POOL_STATUS
    raw_tpu_arg = Path(args.tpu_status)
    tpu_path = discover_tpu_status_path(raw_tpu_arg, project=project, all_queues=all_queues)
    raw_colab_arg = Path(args.colab_config)
    colab_config = discover_colab_config_path(raw_colab_arg, pool_path)
    shared_queue_arg = getattr(args, "shared_queue_dir", None)
    shared_queue_dir = Path(shared_queue_arg).expanduser() if shared_queue_arg else None
    include_extra_shared = shared_queue_dir is None
    colab_bin = find_colab_bin()
    probe_enabled = not args.no_probe
    hosts_enabled = not getattr(args, "no_hosts", False)
    host_specs = _select_host_specs(getattr(args, "hosts", None)) if hosts_enabled else ()

    use_color = False if args.no_color else (True if args.color else sys.stdout.isatty())

    def _probe(sess: str) -> TelemetrySample:
        return probe_vm_nvsmi(
            sess,
            colab_bin=colab_bin,
            colab_config=colab_config,
            timeout_s=args.probe_timeout,
        )

    def _probe_host(spec: RemoteHostSpec) -> HostTelemetrySample:
        return probe_remote_host(
            spec,
            connect_timeout_s=min(4.0, args.ssh_timeout),
            timeout_s=args.ssh_timeout,
            probe_glyco_wq=probe_glyco_wq,
            probe_mtgase_q=probe_mtgase_q,
            probe_peptide_tag_q=probe_peptide_tag_q,
        )

    def _probe_usage() -> dict[str, Any] | None:
        return probe_colab_usage(
            colab_bin=colab_bin,
            colab_config=colab_config,
            timeout_s=args.probe_timeout,
        )

    poller = TelemetryPoller(_probe, probe_interval_s=args.probe_interval)
    host_poller = HostTelemetryPoller(
        host_specs,
        _probe_host,
        probe_interval_s=args.probe_interval,
    )
    usage_poller = ColabUsagePoller(_probe_usage, refresh_interval_s=60.0)

    if args.once:
        raw_pool_data = read_json_safe(pool_path) if pool_path is not None else None
        colab_sessions = read_colab_sessions(colab_config)
        pool_data = merge_pool_and_colab_sessions(
            raw_pool_data,
            colab_sessions,
            prefer_colab_when_pool_dead=prefer_colab_when_pool_dead,
        )
        tpu_data = read_json_safe(tpu_path) if tpu_path is not None else None
        sessions = _collect_live_sessions(pool_data)

        telemetry: dict[str, TelemetrySample] = {}
        host_telemetry: dict[str, HostTelemetrySample] | None = {} if host_specs else None
        usage_data: dict[str, Any] | None = None

        if probe_enabled and (sessions or host_specs):
            with ThreadPoolExecutor(max_workers=3) as pool:
                fut_vm = (
                    pool.submit(poller.probe_once, sessions, args.probe_timeout + 3.0)
                    if sessions
                    else None
                )
                fut_host = (
                    pool.submit(host_poller.probe_once, args.ssh_timeout + 2.0)
                    if host_specs
                    else None
                )
                fut_usage = (
                    pool.submit(usage_poller.probe_once)
                    if sessions
                    else None
                )
                if fut_vm is not None:
                    telemetry = fut_vm.result()
                if fut_host is not None:
                    host_telemetry = fut_host.result()
                if fut_usage is not None:
                    usage_data = fut_usage.result()

        pool_data = merge_pool_and_colab_sessions(
            raw_pool_data,
            colab_sessions,
            usage_data=usage_data,
            prefer_colab_when_pool_dead=prefer_colab_when_pool_dead,
        )
        shared_queue_data = read_shared_gpu_queue(
            queue_dir=shared_queue_dir,
            project=project,
            all_queues=all_queues,
            include_extra=include_extra_shared,
        )
        lines = render_dashboard(
            pool_data,
            tpu_data,
            telemetry,
            host_telemetry=host_telemetry,
            host_specs=host_specs,
            cols=_term_cols(),
            color=use_color,
            probe_enabled=probe_enabled,
            project=project,
            all_queues=all_queues,
            project_display=project_display,
            shared_queue_data=shared_queue_data,
        )
        sys.stdout.write("\n".join(lines) + "\n")
        sys.stdout.flush()
        return 0

    stop_event = threading.Event()

    def _handle_sig(_signum: int, _frame: Any) -> None:
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    if probe_enabled:
        poller.start()
        if host_specs:
            host_poller.start()
        usage_poller.start()

    is_tty = sys.stdout.isatty()
    if is_tty:
        sys.stdout.write("\033[?25l\033[2J\033[H")
        sys.stdout.flush()

    try:
        while not stop_event.is_set():
            tick_start = time.monotonic()
            pool_path = discover_pool_status_path(raw_pool_arg, project=project, all_queues=all_queues)
            colab_config = discover_colab_config_path(raw_colab_arg, pool_path)
            raw_pool_data = read_json_safe(pool_path) if pool_path is not None else None
            colab_sessions = read_colab_sessions(colab_config)
            usage_data = usage_poller.snapshot() if probe_enabled else None
            pool_data = merge_pool_and_colab_sessions(
                raw_pool_data,
                colab_sessions,
                usage_data=usage_data,
                prefer_colab_when_pool_dead=prefer_colab_when_pool_dead,
            )
            tpu_path = discover_tpu_status_path(raw_tpu_arg, project=project, all_queues=all_queues)
            tpu_data = read_json_safe(tpu_path) if tpu_path is not None else None
            if probe_enabled:
                poller.set_sessions(_collect_live_sessions(pool_data))
                telemetry = poller.snapshot()
                host_telemetry = host_poller.snapshot() if host_specs else None
            else:
                telemetry = {}
                host_telemetry = {} if host_specs else None

            shared_queue_data = read_shared_gpu_queue(
                queue_dir=shared_queue_dir,
                project=project,
                all_queues=all_queues,
                include_extra=include_extra_shared,
            )
            lines = render_dashboard(
                pool_data,
                tpu_data,
                telemetry,
                host_telemetry=host_telemetry,
                host_specs=host_specs,
                cols=_term_cols(),
                color=use_color,
                probe_enabled=probe_enabled,
                project=project,
                all_queues=all_queues,
                project_display=project_display,
                shared_queue_data=shared_queue_data,
            )
            if is_tty:
                buf = "\033[H" + "\n".join(f"{ln}\033[K" for ln in lines) + "\n\033[J"
            else:
                buf = "\n".join(lines) + "\n---\n"
            sys.stdout.write(buf)
            sys.stdout.flush()

            elapsed = time.monotonic() - tick_start
            wait_s = max(0.05, args.interval - elapsed)
            stop_event.wait(timeout=wait_s)
    finally:
        poller.stop()
        host_poller.stop()
        usage_poller.stop()
        if is_tty:
            sys.stdout.write("\033[?25h\033[0m\n")
            sys.stdout.flush()
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Live 1s-refresh monitor for Colab, work, cloud, and cloud2 (pw-style).")
    p.add_argument("--interval", type=float, default=1.0, help="UI refresh interval in seconds (default: 1.0).")
    p.add_argument("--probe-interval", type=float, default=4.0, help="GPU/SSH probe interval in seconds (default: 4.0).")
    p.add_argument("--probe-timeout", type=float, default=9.0, help="Per-VM colab exec timeout in seconds (default: 9.0).")
    p.add_argument("--ssh-timeout", type=float, default=6.0, help="Per-host SSH probe timeout in seconds (default: 6.0).")
    p.add_argument("--once", action="store_true", help="Probe once, render one frame, and exit.")
    p.add_argument("--no-probe", action="store_true", help="Skip colab exec and SSH nvidia-smi probing.")
    p.add_argument("--no-hosts", action="store_true", help="Skip remote SSH hosts (work, cloud, cloud2).")
    p.add_argument("--hosts", default=None, help="Comma-separated SSH hosts to probe (default: work,cloud,cloud2).")
    p.add_argument("--pool-status", default=str(DEFAULT_POOL_STATUS), help="Path to colab_pool_status.json.")
    p.add_argument("--tpu-status", default=str(DEFAULT_TPU_STATUS), help="Path to tpu_v6e1_status.json.")
    p.add_argument("--colab-config", default=str(DEFAULT_COLAB_CONFIG), help="Path to colab-cli sessions.json.")
    p.add_argument(
        "--shared-queue-dir",
        default=None,
        help="Override global shared GPU queue dir (default: fleet_config.json queue_dir or ~/.gemini/state/gpu_queue).",
    )
    p.add_argument(
        "--project",
        default=None,
        help="Override auto-detected project (supports: peptide_tag, mTGase, glyco_binders, none, all).",
    )
    p.add_argument(
        "--all-queues",
        action="store_true",
        help="Show all project queues regardless of current working directory.",
    )
    p.add_argument("--color", action="store_true", help="Force ANSI colors even when stdout is not a TTY.")
    p.add_argument("--no-color", action="store_true", help="Disable ANSI colors.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return run_monitor(args)


if __name__ == "__main__":
    raise SystemExit(main())
