
import argparse
import csv
import json
import os


def read_results(path):
    with open(path, encoding="utf-8") as f:
        content = f.read().strip()
    if content.startswith("["):  # also accept a plain JSON list
        return json.loads(content)
    return [json.loads(line) for line in content.splitlines() if line.strip()]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input", help="results .jsonl written by speechLM_transcriber.py --out")
    p.add_argument("output", nargs="?", help="default: same name with .csv")
    p.add_argument("--full", action="store_true", help="keep all fields (audio_path, text, reference, ...)")
    a = p.parse_args()

    rows = read_results(a.input)
    output = a.output or os.path.splitext(a.input)[0] + ".csv"

    if a.full:
        columns = [c for c in rows[0] if c not in ("words", "score", "language")]  # always empty/constant
        table = [[r.get(c, "") for c in columns] for r in rows]
    else:
        columns = ["utt_id", "ground_truth", "prediction", "wer", "duration", "hit_cap"]
        table = [[os.path.splitext(os.path.basename(r["audio_path"]))[0], r.get("reference", ""), r["text"],
                  r.get("wer", ""), r.get("duration", ""), r.get("hit_cap", "")] for r in rows]

    with open(output, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(table)
    print(f"wrote {len(table)} rows to {output}")


if __name__ == "__main__":
    main()