
import argparse
import csv
import json
import os

SEPARATORS = {"semicolon": ";", "tab": "\t", "comma": ","}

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
    p.add_argument("--sep", default="semicolon", choices=SEPARATORS, help="column separator (default: semicolon)")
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

    sep = SEPARATORS[a.sep]
    clashes = sum(sep in str(v) for row in table for v in row)
    if clashes:  # still valid (those fields get quoted), but naive viewers will split them
        print(f"note: '{a.sep}' appears inside {clashes} fields; they are quoted, but prefer another --sep")

    with open(output, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, delimiter=sep)
        writer.writerow(columns)
        writer.writerows(table)
    print(f"wrote {len(table)} rows to {output} (separator: {a.sep})")


if __name__ == "__main__":
    main()