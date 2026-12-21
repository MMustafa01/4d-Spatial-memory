#!/usr/bin/env python3
"""Run DAAAM's own OC-NaVQA evaluation (scripts/eval_navqa.py) on a segment's question file.

DAAAM's script reads questions from QUESTIONS_DIR / <seq> / QUESTION_FILE and writes results to
OUTPUT_DIR, both fixed in the script. This wrapper imports it unchanged and only resets those two
module constants: QUESTION_FILE becomes the absolute path of the segment's question file (joining a
path onto an absolute path yields that absolute path, so DAAAM's load_questions reads it as is) and
OUTPUT_DIR a separate folder, so full-sequence results are never mixed with segment results.
Scoring, agent, seeds, temporal filtering and the corrected-annotation CSV are DAAAM's.

Needs what eval_navqa.py needs (EVAL.md): the post-processed clustered_dsg_with_summaries.json with
background_objects.yaml next to it, OPENAI_API_KEY in the environment, a GPU for the retrieval encoders.
Run inside the DAAAM image, e.g.:

  python3 analysis/eval_navqa_segment.py --daaam-dir /opt/ros2_ws/src/daaam \\
      --questions analysis/results/seq3_segment/segment_questions.json \\
      --out $RUN_DIR/oc_navqa_segment  3=$RUN_DIR/output/coda/out_*/clustered_dsg_with_summaries.json
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--daaam-dir", required=True, type=Path, help="DAAAM repo root (has scripts/eval_navqa.py)")
    p.add_argument("--questions", required=True, type=Path, help="segment_questions.json from qa_segment.py")
    p.add_argument("--out", required=True, type=Path, help="results folder (separate from full-sequence runs)")
    a, dsg_args = p.parse_known_args()

    questions = a.questions.resolve()
    seg = json.load(open(questions)).get("segment", {})
    seqs = {int(x.partition("=")[0]) for x in dsg_args}
    assert seqs == {seg.get("sequence")}, f"DSG sequences {seqs} do not match the question file {seg}"

    spec = importlib.util.spec_from_file_location("eval_navqa", a.daaam_dir / "scripts" / "eval_navqa.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    ev.QUESTION_FILE = str(questions)
    ev.OUTPUT_DIR = a.out.resolve()
    assert ev.QUESTIONS_DIR / "3" / ev.QUESTION_FILE == questions        # absolute path wins
    print(f"segment {seg}: questions {questions}, results -> {ev.OUTPUT_DIR}")
    ev.main(dsg_args)


if __name__ == "__main__":
    sys.exit(main())
