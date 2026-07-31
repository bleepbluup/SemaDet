# Ghidra CFG Extraction Scripts

This directory contains the **real Ghidra headless integration** described
in Section III.A of the paper, kept separate from the synthetic demo
pipeline used for grading/demonstration (see the top-level
[`README.md`](../README.md) and `src/semadet/config.py` for why synthetic
data is used by default).

## Files

- `extract_cfg_ghidra.py` — Ghidra Jython post-script. Extracts the
  inter-procedural CFG of a loaded binary (basic-block nodes + control-
  transfer edges), annotates each node with its normalized P-Code opcode
  sequence, resolved Windows API call set, and block size, and writes the
  result as a JSON file using the exact same schema
  (`semadet.data.graph_schema.GraphSample`) produced by the synthetic
  generator. **This file must be run by Ghidra itself**, not by a plain
  Python interpreter — it imports `ghidra.*` modules that only exist
  inside Ghidra's embedded Jython runtime.
- `batch_extract.sh` — convenience shell driver that loops over a manifest
  CSV of samples and invokes Ghidra's `analyzeHeadless` once per sample.

## Prerequisites

1. A local installation of **Ghidra 11.x** (matching the paper's Sec
   III.A). Download from
   [https://github.com/NationalSecurityAgency/ghidra/releases](https://github.com/NationalSecurityAgency/ghidra/releases).
2. `JAVA_HOME` pointing at a JDK 17+ install (Ghidra 11.x requirement).
3. A directory of PE executables you are **authorized to analyze**
   (e.g. your own compiled test binaries, or malware samples obtained
   and handled under your institution's authorized malware-research
   protocol, in an isolated analysis VM).

## Running against a single sample

```bash
$GHIDRA_INSTALL_DIR/support/analyzeHeadless \
    ~/ghidra_projects semadet_proj \
    -import /path/to/sample.exe \
    -scriptPath /path/to/semadet/ghidra_scripts \
    -postScript extract_cfg_ghidra.py \
        /path/to/semadet/data/raw_graphs W32_Simile W32_Simile W32_Simile__base01 3
```

Positional arguments to `extract_cfg_ghidra.py` (passed after
`-postScript extract_cfg_ghidra.py`):

| # | Name | Example | Notes |
|---|------|---------|-------|
| 1 | `output_dir` | `data/raw_graphs` | Directory the JSON file is written to |
| 2 | `label` | `W32_Simile` | One of `benign`, `W32_Simile`, `Win32_MetaPHOR`, `Win32_Evol` |
| 3 | `family_or_NONE` | `W32_Simile` | Same as label for malware, literal `NONE` for benign |
| 4 | `base_id` | `W32_Simile__base01` | Groups metamorphic generations of the same base sample (Sec IV.A anti-leakage requirement) |
| 5 | `generation_index` | `3` | Integer index of this variant within its lineage |

## Batch processing

```bash
./batch_extract.sh "$GHIDRA_INSTALL_DIR" ./samples ./manifest.csv ./data/raw_graphs
```

with `manifest.csv` rows of the form:

```
simile_g00.exe,W32_Simile,W32_Simile,W32_Simile__base01,0
simile_g01.exe,W32_Simile,W32_Simile,W32_Simile__base01,1
notepad.exe,benign,NONE,benign__notepad,0
```

## Output

One `<sample_id>.json` file per analyzed binary, written in exactly the
schema documented in `src/semadet/data/graph_schema.py`. Once produced,
these files can be dropped into `data/raw_graphs/` alongside (or instead
of) the synthetic generator's output — every downstream pipeline stage
(`scripts/02_build_features.py` onward) is agnostic to the CFG's origin.

## Safety note

`extract_cfg_ghidra.py` performs **static disassembly only** — it never
executes the analyzed binary. Nonetheless, always run this against
untrusted or malicious binaries only inside an isolated,
network-disconnected analysis VM that you are authorized to operate.
