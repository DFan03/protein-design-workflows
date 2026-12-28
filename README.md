# Protein-Design Control Plane Hub

A multi-project computational protein-engineering control plane orchestrating **de novo binder design**, **spontaneous covalent tag–catcher engineering**, **enzyme specificity redesign**, and **multi-receptor agonist mimetics** across a distributed multi-GPU fleet (`work` A100, `cloud` 4× RTX 4090, burst nodes, and Colab pools).

---

## Project Portfolio

| Project | Target & Engineering Goal | Pipeline Highlights | Headline Verified Stat | Repo / Status |
|---|---|---|---|---|
| **[`factorC-binder/`](https://github.com/DFan03/factorC-binder)** | Glycan-aware binders for *Tachypleus tridentatus* Factor C (`N624` Sushi 4 & `A3G3F` 4-point AND-gate) for recombinant LPS-detection assays | Intact `arm2` RFD4-Proteina, `SolubleMPNN`, pre-filter `tmol` FastRelax, `ReGlyco` blocking, `v1.0` locked gates | **`14×` intact-clash reduction** (`57.7%` vs `4.1%`); **`9,420` backbones / `9,359` AF3 complexes** -> `16` designs + `16` `-ctl` controls | [`DFan03/factorC-binder`](https://github.com/DFan03/factorC-binder) |
| **[`peptide_tag/`](https://github.com/DFan03/peptide-tag)** | FTO-clean, `0-Cys` spontaneous covalent mini-tag (`14 aa`) + universal Catcher (`92–108 aa`) in PBS | `v3.1.1` logit-gated AF3 + `1->3` Zone-2 explicit MD + `3×2 ns` TI + `apo` cleft stress test | **`17` `ORDER-LOCKED` finalists** (`11.9–13.1` GPU-h amortized / finalist; **`4.6%`** backbone-to-lock on `w10o_flapfree`) | [`DFan03/peptide-tag`](https://github.com/DFan03/peptide-tag) |
| **[`mTGase/`](https://github.com/DFan03/mTGase)** | *S. mobaraensis* transglutaminase redesign for one-step native `N297`-glycosylated IgG1 Fc (`Q295`) conjugation | Dual rational + `RFD4` lines, 2-state AF3 (`active`/`zymogen`), 3-state MD + `SMD` release, 100% Merck-free | **`15`-tube blinded master order** (`13` Merck-free, `0/13` sticky flags); `min5` cured `N253` flip (`5/5` AF3, `G2F` unlocked) | [`DFan03/mTGase`](https://github.com/DFan03/mTGase) |
| **[`tgf_beta/`](https://github.com/DFan03/tgf-beta)** | Monomer-first & `2-in-1` cis-clasped mimetic binders for human `ALK5` + `TGFBR2` ectodomains | `v1.0-locked` 21-gate YAML, 3-state binding law (`AF3` + `AF2-IG`), `<=5.0 Å` binary pose guard, paralog panel | **`3,600` RFD4 rollouts in `10.5 h`** (`0` Colab failures); **`48`-well hybrid plate locked** (`18/18` binary-AF3-verified mimics) | [`DFan03/tgf-beta`](https://github.com/DFan03/tgf-beta) |

---

## Shared Control-Plane Architecture

All four projects follow a strict **Two-Plane & Two-Audience** split:

1. **Control Plane (`<CONTROL_HOST>:<CONTROL_ROOT>/<project>/`):** Lightweight scripts, locked YAML gate schemas, `pytest` suites, agent memory/hooks, and `docs/HANDOFF.md`. Zero bulky trajectories, structures, or HTML/Excel deliverables are committed to git.
2. **Compute & Deliverables Plane (`work:<DATA_ROOT>/protein-design/<project>/`):** Heavy GPU execution, trajectories, AF3/MD caches, and human-facing `deliverables/{html,pymol,reports,orders,briefs}/`.

### Shared Hub Utilities (`scripts/`)
- `scripts/colab_watch.py` — Event-driven Colab GPU/TPU pool monitor and log tracker.
- `scripts/token_audit.py` — Session token-usage audit across local agent trajectory DBs.
- `scripts/pymol` — Shared PyMOL automation entrypoints.

### Global Fleet Queue
All production GPU jobs across projects route through the shared multi-GPU fleet queue (targeting full utilization and VRAM-aware co-location across `work`, `cloud`, and Colab):

```bash
python3 ~/.gemini/skills/it-ops/scripts/gpu_fleet_queue.py enqueue \
  --job-id <id> --job-type <md|af3|rfd4|af2|mpnn|relax> \
  --vram-mib <mib> --command "<cmd with {gpu_id}>"
```

---

## License

Released under the [MIT License](LICENSE).
