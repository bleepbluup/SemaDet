"""
extract_cfg_ghidra.py
======================

Ghidra headless Python script implementing Section III.A of the paper:

    "All binary samples are processed using Ghidra 11.x in headless mode
    via its Python scripting API. For each executable, we extract the
    inter-procedural CFG: nodes represent basic blocks (maximal
    straight-line code sequences), and directed edges represent control
    transfers (conditional branches, unconditional jumps, and calls).
    Each node is annotated with the following semantic attributes derived
    from its P-Code intermediate representation:
      - Opcode sequence: the normalized sequence of P-Code mnemonics,
        stripped of operand values
      - System call set: the set of Windows API functions called within
        the block
      - Block size: instruction count as a scalar feature
    Operand values (immediate constants, memory addresses, register
    names) are deliberately excluded from node features [...]"

This script is meant to be run BY Ghidra itself (it imports `ghidra.*`
modules that are only available inside the Ghidra Jython/Python
environment), not by a plain `python3 extract_cfg_ghidra.py`. See
"How to run" below.

Output format
-------------
Writes one JSON file per analyzed binary using the exact schema defined
in `semadet.data.graph_schema.GraphSample`, so its output is a drop-in
replacement for `semadet.data.synthetic_generator` output -- every
downstream stage (feature extraction, GNN training, baselines,
attribution) requires no code changes to consume real Ghidra-extracted
CFGs instead of synthetic ones.

How to run (headless mode)
---------------------------
    $GHIDRA_INSTALL_DIR/support/analyzeHeadless \\
        <ghidra_project_dir> <ghidra_project_name> \\
        -import /path/to/sample.exe \\
        -scriptPath /path/to/semadet/ghidra_scripts \\
        -postScript extract_cfg_ghidra.py \\
            <output_dir> <label> <family_or_NONE> <base_id> <generation_index>

Example, labeling a sample as generation 3 of W32/Simile base "base01":

    analyzeHeadless ~/ghidra_projects semadet_proj \\
        -import samples/simile_g03.exe \\
        -scriptPath semadet/ghidra_scripts \\
        -postScript extract_cfg_ghidra.py \\
            data/raw_graphs W32_Simile W32_Simile W32_Simile__base01 3

For a benign sample:

    analyzeHeadless ~/ghidra_projects semadet_proj \\
        -import samples/notepad.exe \\
        -scriptPath semadet/ghidra_scripts \\
        -postScript extract_cfg_ghidra.py \\
            data/raw_graphs benign NONE benign__notepad 0

Batch processing an entire directory of samples is left to a thin wrapper
shell/Python driver outside of Ghidra (e.g. iterate over files and invoke
analyzeHeadless once per file, or use `-process` glob support built into
analyzeHeadless); see docs/SemaDet_Implementation_and_Setup_Guide.docx
for a ready-to-copy batch driver example.

Security note
--------------
This script performs *static* disassembly only. It never executes the
analyzed binary. As with any malware-analysis tooling, only run this
against samples inside an isolated, network-disconnected analysis VM/
sandbox that you are authorized to operate, and never on a general-purpose
host.
"""
from __future__ import annotations

import json
import os
import sys

# ``getScriptArgs``, ``currentProgram`` and the ``ghidra.*`` imports below
# are injected into the script's global namespace by the Ghidra Jython
# runtime at execution time; they do not exist under a normal CPython
# interpreter, hence this file cannot be unit-tested outside Ghidra.
from ghidra.program.model.block import BasicBlockModel  # noqa: E402
from ghidra.util.task import ConsoleTaskMonitor  # noqa: E402
from ghidra.program.model.symbol import RefType  # noqa: E402


def get_script_args():
    args = getScriptArgs()  # noqa: F821  (Ghidra-injected global)
    if len(args) < 5:
        raise ValueError(
            "Expected 5 args: <output_dir> <label> <family_or_NONE> "
            "<base_id> <generation_index>"
        )
    output_dir, label, family, base_id, generation_index = args[:5]
    family = None if family == "NONE" else family
    return output_dir, label, family, base_id, int(generation_index)


def normalize_pcode_mnemonic(pcode_op):
    """Return the bare P-Code mnemonic (e.g. 'INT_ADD'), matching the
    paper's requirement to strip operand values (Sec III.A)."""
    return pcode_op.getMnemonic()


def collect_api_calls_for_block(code_block, listing, ref_manager):
    """Return the set of Windows API function names called from any
    instruction within `code_block`, resolved via Ghidra's reference
    manager (handles both direct CALL targets and resolved thunks)."""
    apis = set()
    instructions = listing.getInstructions(code_block, True)
    for instr in instructions:
        refs = instr.getReferencesFrom()
        for ref in refs:
            if ref.getReferenceType() == RefType.UNCONDITIONAL_CALL or ref.getReferenceType().isCall():
                to_addr = ref.getToAddress()
                func = getFunctionAt(to_addr)  # noqa: F821 (Ghidra-injected)
                if func is not None and not func.isThunk():
                    apis.add(func.getName())
                elif func is not None and func.isThunk():
                    thunked = func.getThunkedFunction(True)
                    if thunked is not None:
                        apis.add(thunked.getName())
    return sorted(apis)


def extract_opcode_sequence_for_block(code_block, listing):
    """Return the normalized P-Code opcode sequence for a basic block,
    concatenating the P-Code ops of every instruction in address order."""
    opcodes = []
    instructions = listing.getInstructions(code_block, True)
    for instr in instructions:
        for pcode_op in instr.getPcode():
            opcodes.append(normalize_pcode_mnemonic(pcode_op))
    return opcodes


def extract_cfg(program):
    """Build the inter-procedural CFG for `program`.

    Nodes: every basic block returned by Ghidra's BasicBlockModel across
    every defined function (inter-procedural, per Sec III.A: "we extract
    the inter-procedural CFG").
    Edges: destinations of each block (branches, conditional branches,
    fallthrough, and calls into other functions' entry blocks).
    """
    monitor = ConsoleTaskMonitor()
    listing = program.getListing()
    ref_manager = program.getReferenceManager()
    block_model = BasicBlockModel(program)

    blocks = list(block_model.getCodeBlocks(monitor))
    block_index = {str(b.getFirstStartAddress()): i for i, b in enumerate(blocks)}

    nodes = []
    edges = []

    for i, block in enumerate(blocks):
        opcodes = extract_opcode_sequence_for_block(block, listing)
        api_calls = collect_api_calls_for_block(block, listing, ref_manager)
        nodes.append({
            "id": i,
            "opcodes": opcodes,
            "api_calls": api_calls,
            "block_size": listing.getNumInstructions() and len(opcodes) or len(opcodes),
        })

        dest_iter = block.getDestinations(monitor)
        while dest_iter.hasNext():
            dest = dest_iter.next()
            dest_block = dest.getDestinationBlock()
            key = str(dest_block.getFirstStartAddress())
            if key in block_index:
                edges.append([i, block_index[key]])

    return nodes, edges


def main():
    output_dir, label, family, base_id, generation_index = get_script_args()
    program = currentProgram  # noqa: F821 (Ghidra-injected global)

    nodes, edges = extract_cfg(program)

    sample_name = program.getName()
    sample_id = "{0}__gen{1:03d}".format(base_id, generation_index)

    graph_sample = {
        "sample_id": sample_id,
        "label": label,
        "family": family,
        "base_id": base_id,
        "generation_index": generation_index,
        "nodes": nodes,
        "edges": edges,
    }

    if not os.path.isdir(output_dir):
        os.makedirs(output_dir)

    out_path = os.path.join(output_dir, sample_id + ".json")
    with open(out_path, "w") as fh:
        json.dump(graph_sample, fh, indent=2)

    print("[extract_cfg_ghidra] Wrote {0} nodes / {1} edges -> {2}".format(
        len(nodes), len(edges), out_path))


if __name__ == "__main__":
    main()
