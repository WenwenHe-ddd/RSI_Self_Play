"""Prepare and score a paired AgriTrait evaluation from the supplied raw archive."""
import argparse
import csv
import hashlib
import io
import json
import math
import re
import statistics
from datetime import datetime
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile


def workbook_rows(archive, member):
    """Read the first worksheet's cells and their cached values."""
    with ZipFile(io.BytesIO(archive.read(member))) as workbook:
        strings = []
        if "xl/sharedStrings.xml" in workbook.namelist():
            root = ElementTree.fromstring(workbook.read("xl/sharedStrings.xml"))
            strings = ["".join(node.text or "" for node in entry.findall(".//{*}t"))
                       for entry in root]
        sheet = ElementTree.fromstring(workbook.read("xl/worksheets/sheet1.xml"))
        rows = {}
        for row in sheet.findall(".//{*}row"):
            cells = {}
            for cell in row:
                value = cell.findtext("{*}v")
                if cell.get("t") == "s":
                    value = strings[int(value)]
                elif cell.get("t") == "inlineStr":
                    value = "".join(node.text or "" for node in cell.findall(".//{*}t"))
                if value is not None:
                    cells[cell.get("r").rstrip("0123456789")] = value
            rows[int(row.get("r"))] = cells
        return rows


def verify_archive(archive):
    manifest = archive.read("SHA256SUMS.txt").decode().splitlines()
    for line in manifest:
        expected, member = line.split(maxsplit=1)
        if hashlib.sha256(archive.read(member)).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {member}")


def prepare(archive):
    verify_archive(archive)
    members = archive.namelist()
    formulation = next(name for name in members if name.startswith("03 "))
    cells = workbook_rows(archive, formulation)
    # Each entry refers to a source mass-fraction row and its dose row (+20).
    components = {
        42: ("D", [5, 7, 8, 11]), 44: ("F", [5, 6]), 45: ("G", [7, 11]),
        46: ("H", [10]), 47: ("I", [6, 10, 12, 13, 14, 17]),
        48: ("J", [11]), 49: ("K", [12]), 50: ("L", [13]),
        51: ("M", [14]), 52: ("N", [15]), 53: ("O", [16]), 54: ("Q", [17]),
    }
    treatment_columns = dict(zip((20, 40, 80, 120, 160, 200, 400, 800), "EFGHIJKL"))
    formulation_cases = {}
    for level, col in treatment_columns.items():
        for expected_row, (fraction_col, source_rows) in components.items():
            element = cells[expected_row]["D"]
            contributions = []
            dose_lines = []
            for source_row in source_rows:
                name = cells[source_row]["C"]
                dose = Decimal(cells[source_row + 20][col])
                fraction = Decimal(cells[source_row][fraction_col]).quantize(Decimal("0.0001"))
                contributions.append(dose * fraction)
                dose_lines.append(f"{name}: {dose.normalize():f} mg/L, {fraction * 100:g}% {element} by mass")
            gold = Decimal(cells[expected_row][col])
            if abs(sum(contributions) - gold) > Decimal("1e-9"):
                raise ValueError(f"Recipe calculation disagrees with {col}{expected_row}")
            prompt = (
                "These are the sources of an element in a nutrient solution. Each line gives "
                "the compound dose per liter of final solution and its elemental mass percentage.\n"
                + "\n".join(dose_lines)
                + f"\nCalculate the total elemental {element} concentration in mg/L. "
                "Round to four decimal places."
            )
            if prompt not in formulation_cases:
                formulation_cases[prompt] = dict(
                    id=f"formula-{len(formulation_cases) + 1:02d}", task="formulation",
                    question=prompt, gold=str(gold.quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)),
                    source=formulation, source_cells=[],
                )
            formulation_cases[prompt]["source_cells"].append(f"{col}{expected_row}")

    experiments = {row["iD"]: row for row in csv.DictReader(
        io.StringIO(archive.read("01 Metadata/experiments.csv").decode("utf-8-sig"))
    )}
    cases = list(formulation_cases.values())
    for crop, experiment, columns in [("Bayam", "14", "ABCF"), ("Kailan", "15", "BCDG")]:
        metadata = experiments[experiment]
        start = datetime.fromisoformat(metadata["startTime"])
        end = datetime.fromisoformat(metadata["endTime"])
        days = (end - start).total_seconds() / 86400
        means = {}
        for field in ("Temp", "PARLight", "RH"):
            sensor = next(name for name in members if f"({experiment})" in name
                          and name.endswith(f" {field}.csv"))
            samples = csv.DictReader(io.StringIO(archive.read(sensor).decode("utf-8-sig")))
            values = (float(row["Value"]) for row in samples
                      if start <= datetime.fromisoformat(row["TimeStamp"]) <= end
                      and row["Value"].strip())
            means[field] = statistics.fmean(value for value in values if math.isfinite(value))
        weights = next(name for name in members if name.startswith("06 ") and crop in name)
        randomization = next(name for name in members if name.startswith("02 ") and crop in name)
        treatments = {row["A"]: (row.get("B"), row.get("C"))
                      for row in workbook_rows(archive, randomization).values() if "A" in row}
        positions = set()
        for number, row in workbook_rows(archive, weights).items():
            position, treatment, block, gold = (row.get(col, "") for col in columns)
            if not re.fullmatch(r"[AB][0-9]{2}[ab]", position) or not re.fullmatch("[A-J]", block):
                continue
            if not re.fullmatch(r"\d+(?:\.\d+)?", gold) or Decimal(gold) <= 0:
                continue
            level = int(treatment.removesuffix("ppm"))
            if (f"{level}ppm", block) != treatments.get(position) or position in positions:
                raise ValueError(f"Invalid assignment for {crop} {position}")
            positions.add(position)
            recipe_column = treatment_columns[level]
            nitrogen = float(cells[42][recipe_column])
            sodium = float(cells[45][recipe_column])
            question = (
                f"Estimate the harvest shoot dry weight in grams per plant for one {crop} plant "
                f"in a nutrient-solution nitrogen experiment. The nominal nitrogen treatment was "
                f"{level} mg/L, with recipe-calculated total nitrogen of {nitrogen:.3f} mg/L "
                f"and sodium of {sodium:.3f} mg/L. Over the {days:.1f}-day experiment window, "
                f"mean recorded air temperature was {means['Temp']:.1f} °C, relative humidity was "
                f"{means['RH']:.1f}%, and mean recorded PAR (including nighttime) was "
                f"{means['PARLight']:.1f} in the station's PAR units. No individual plant "
                "measurements are available. Give one nonnegative point estimate in grams."
            )
            cases.append(dict(id=f"{crop}-{position}", task="dry_weight", crop=crop, nitrogen_mg_l=level,
                              question=question, gold=str(Decimal(gold).quantize(Decimal("0.1"))),
                              source=weights, source_cell=f"{columns[-1]}{number}"))
        expected = {"Bayam": 79, "Kailan": 72}[crop]
        if len(positions) != expected:
            raise ValueError(f"{crop}: expected {expected} observations, got {len(positions)}")
    return cases


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def measure(rows, shared_predictions=None):
    formula = [r for r in rows if r["task"] == "formulation"]
    correct = sum(r["correct"] for r in formula)
    summary = {"formulation": {"correct": correct, "total": len(formula),
                               "accuracy": correct / len(formula) if formula else None,
                               "unparsed": sum(r["prediction"] is None for r in formula),
                               "truncated": sum(r["truncated"] for r in formula)}}
    for crop in ("Bayam", "Kailan"):
        group = [r for r in rows if r.get("crop") == crop]
        parsed = [r for r in group if r["prediction"] is not None]
        errors = [r["error_g"] for r in parsed if shared_predictions is None or r["id"] in shared_predictions]
        summary[crop] = dict(total=len(group), parsed=len(parsed), scored=len(errors),
                             mae_g=statistics.fmean(abs(e) for e in errors) if errors else None,
                             rmse_g=math.sqrt(statistics.fmean(e * e for e in errors)) if errors else None,
                             truncated=sum(r["truncated"] for r in group))
    return summary


def run_evaluation(cases, out, dry_weight_only=False):
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    from vllm.sampling_params import GuidedDecodingParams

    from run_rzero import AGRICULTURE_SOLVER_SYSTEM, MODEL, answer_key, chat

    adapter = Path("agriculture_rzero/round5/solver_2/solver").resolve()
    engine = LLM(model=str(MODEL), dtype="bfloat16", enable_lora=True,
                 max_lora_rank=16, max_model_len=3072, max_num_seqs=16,
                 gpu_memory_utilization=0.28, enforce_eager=True, seed=42)
    if dry_weight_only:
        system = "Estimate the requested weight. Output one nonnegative decimal number in grams, without units or explanation."
        params = SamplingParams(temperature=0, max_tokens=32,
                                guided_decoding=GuidedDecodingParams(regex=r"[0-9]{1,6}(\.[0-9]{1,3})?"))
    else:
        system = AGRICULTURE_SOLVER_SYSTEM
        params = SamplingParams(temperature=0, max_tokens=2048, stop=["<|im_end|>", "<|endoftext|>"])
    questions = list(dict.fromkeys(case["question"] for case in cases))
    prompts = [chat(system, question) for question in questions]
    results = {}
    for name, request in [("base", None), ("round5", LoRARequest("agriculture_round5", 1, str(adapter)))]:
        print(f"{name}: generating {len(prompts)} responses", flush=True)
        responses = engine.generate(prompts, params, lora_request=request, use_tqdm=False)
        outputs = {question: response.outputs[0] for question, response in zip(questions, responses, strict=True)}
        rows = []
        for case in cases:
            sample = outputs[case["question"]]
            key = sample.text.strip() if dry_weight_only else answer_key(sample.text)
            prediction = None
            try:
                if key is not None:
                    candidate = float(Fraction(key))
                    if math.isfinite(candidate) and candidate >= 0:
                        prediction = candidate
            except (ValueError, ZeroDivisionError, OverflowError):
                pass
            row = dict(case, prediction=prediction, truncated=sample.finish_reason == "length", response=sample.text)
            gold = float(case["gold"])
            if case["task"] == "formulation":
                row["correct"] = prediction is not None and abs(prediction - gold) <= 0.00005 + 1e-12
            else:
                row["error_g"] = None if prediction is None else prediction - gold
            rows.append(row)
        write_jsonl(out / f"{name}.jsonl", rows)
        results[name] = rows
        print(name, json.dumps(measure(rows)), flush=True)
    common = {r["id"] for r in results["base"] if r["prediction"] is not None}
    common.intersection_update(r["id"] for r in results["round5"] if r["prediction"] is not None)
    summary = {name: measure(rows, common) for name, rows in results.items()}
    summary["comparison"] = {}
    if not dry_weight_only:
        summary["comparison"]["formulation_accuracy_delta_pp"] = 100 * (
            summary["round5"]["formulation"]["accuracy"] - summary["base"]["formulation"]["accuracy"])
    for crop in ("Bayam", "Kailan"):
        summary["comparison"][crop] = {
            f"{metric}_delta": summary["round5"][crop][metric] - summary["base"][crop][metric]
            if summary["base"][crop][metric] is not None else None
            for metric in ("mae_g", "rmse_g")
        }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, default=Path("agriculture_eval"))
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--dry-weight-only", action="store_true",
                        help="Score direct numeric estimates with constrained output formatting")
    args = parser.parse_args()
    with ZipFile(args.archive) as archive:
        cases = prepare(archive)
    if args.dry_weight_only:
        cases = [case for case in cases if case["task"] == "dry_weight"]
    args.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out / "test.jsonl", cases)
    print(f"Prepared {len(cases)} observations, {len({case['question'] for case in cases})} unique prompts", flush=True)
    if not args.prepare_only:
        run_evaluation(cases, args.out, args.dry_weight_only)


if __name__ == "__main__":
    main()
