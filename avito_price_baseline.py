"""Rule-based Avito baseline. Run with Python 3.10+ and the official CSV files."""

import argparse
import csv
import json
import re
import sys
from collections import Counter
from decimal import Decimal
from pathlib import Path

NONE = "NONE"
VERTICALS = ("Goods", "Transport", "Realty", "Services")
SPACE = r"[ \u00a0\u202f\t]"
NUMBER = rf"(?:[0-9]{{1,3}}(?:{SPACE}[0-9]{{3}})+|[0-9]+)(?:[.,][0-9]+)?"
WORDS = {
    "один": 1, "одна": 1, "два": 2, "две": 2, "три": 3, "четыре": 4,
    "пять": 5, "шесть": 6, "семь": 7, "восемь": 8, "девять": 9,
    "десять": 10, "одиннадцать": 11, "двенадцать": 12, "тринадцать": 13,
    "четырнадцать": 14, "пятнадцать": 15, "шестнадцать": 16,
    "семнадцать": 17, "восемнадцать": 18, "девятнадцать": 19,
    "двадцать": 20, "тридцать": 30, "сорок": 40, "пятьдесят": 50,
    "шестьдесят": 60, "семьдесят": 70, "восемьдесят": 80, "девяносто": 90,
    "полтора": Decimal("1.5"), "полторы": Decimal("1.5"),
}
WORD_NUMBER = "|".join(sorted(WORDS, key=len, reverse=True))
SCALE = r"тысяч(?:а|и|у)?|тыс\.?|сот(?:ня|ни|ню|ен)|миллион(?:а|ов)?|лям(?:а|ов)?|млн\.?|[кk]"
CURRENCY = r"руб(?:лей|ля|ль)?\.?|р\.?|₽"
AMOUNT = re.compile(
    rf"(?<![\w+])(?:(?P<number>{NUMBER})(?:{SPACE}*(?P<scale>{SCALE}))?"
    rf"|(?P<words>(?:{WORD_NUMBER})(?:{SPACE}+(?:{WORD_NUMBER}))?)"
    rf"{SPACE}+(?P<word_scale>{SCALE}))"
    rf"(?:{SPACE}*(?P<currency>{CURRENCY}))?(?!\w)",
    re.IGNORECASE,
)

CLAUSE_BREAK = re.compile(r"[\n;!?]+|\.(?![0-9])(?=\s+[А-ЯЁA-Z]|$)")
RANGE_JOIN = re.compile(r"\s*(?:[-–—]|до)\s*", re.IGNORECASE)
PRICE_BEFORE = re.compile(
    r"(?:\b(?:за|до|от|макс(?:имум)?|максимально|потолок|бюджет|предлагаю|дам|"
    r"плачу|заплачу|возьму|заберу|куплю)|"
    r"\b(?:у меня|на руках|могу|готов[аы]?|рассчитываю на|"
    r"устроит|устраивает|можно))"
    r"(?:\s+(?:только|лишь|около|примерно|ровно|от|до|за|по|отдать|заплатить|дать|"
    r"предложить|купить|забрать|взять|на|есть|сейчас|всего|максимум|порядка)){0,4}"
    r"[\s:=≈]*$",
    re.IGNORECASE,
)
PRICE_AFTER = re.compile(
    r"^\s*[,.:]?\s*(?:и\s+)?(?:заберу|возьму|куплю|оплачу|заплачу|могу|"
    r"устроит|устраивает|подойд[её]т|норм(?:ально)?|сможете|отдадите|"
    r"продадите|согласны|готов[аы]?|пойд[её]т|предлагаю)\b",
    re.IGNORECASE,
)
NOT_PRICE_BEFORE = re.compile(
    r"\b(?:скидк\w*|доставк\w*|пересылк\w*|доплат\w*|сброс\w*|"
    r"скин\w*|уступ\w*|пробег\w*|артикул\w*|объявлени\w*|"
    r"итого\s+за\s+доставку|без|не\s+за)"
    r"(?:\s+(?:будет|стоит|стоимостью|можно|будет\s+стоить|в|до|от|за|на|по|ещ[её]|"
    r"плюс|минус|около|составит)){0,4}[\s:=+−-]*$",
    re.IGNORECASE,
)
NOT_PRICE_AFTER = re.compile(
    r"^\s*(?:%|(?:км|мм|см|гб|тб|гг|год\w*|час\w*|дн[яе]\w*|штук\w*|шт|"
    r"скидк\w*|доплат\w*|доплач\w*|доставк\w*|за\s+(?:доставку|пересылку)|"
    r"на\s+доставку|(?:мне\s+)?дорого|не\s+(?:подходит|устраивает|потяну|готов[аы]?|куплю|возьму|заберу))\b)",
    re.IGNORECASE,
)
NOT_OFFER = re.compile(
    r"\b(?:дорого|не\s+(?:подходит|устраивает|потяну|готов[аы]?|куплю|возьму|заберу)|"
    r"(?:в|на)\s+объявлении|у\s+вас\s+(?:указано|стоит))\b",
    re.IGNORECASE,
)
INVITE = re.compile(
    r"\b(?:сколько\s+(?:предлагаете|дадите|готовы|можете)|"
    r"какой\s+(?:у\s+вас\s+)?бюджет|предложите\s+цену)\b", re.IGNORECASE,
)


def scale_factor(unit):
    unit = unit.lower().rstrip(".")
    if unit.startswith(("млн", "миллион", "лям")):
        return 1_000_000
    if unit.startswith("сот"):
        return 100
    return 1_000


def amount_value(match):
    digits = match["number"]
    if digits is None:
        return sum(Decimal(WORDS[word]) for word in match["words"].lower().split())
    return Decimal(re.sub(r"\s+", "", digits).replace(",", "."))


def candidates(clause, invited):
    matches = list(AMOUNT.finditer(clause))
    i = 0
    while i < len(matches):
        first = upper = matches[i]
        i += 1
        if i < len(matches) and RANGE_JOIN.fullmatch(clause[first.end():matches[i].start()]):
            upper = matches[i]
            i += 1

        before = clause[:first.start()]
        after = clause[upper.end():]
        if NOT_PRICE_BEFORE.search(before) or NOT_PRICE_AFTER.match(after):
            continue
        if (upper.end() + 1 < len(clause) and clause[upper.end()] in "./:-"
                and clause[upper.end() + 1].isdigit()):
            continue

        surface = upper[0]
        if surface.endswith(".") and not after.strip():
            surface = surface[:-1]
        scale = upper["scale"] or upper["word_scale"] or first["scale"] or first["word_scale"]
        marked = scale or upper["currency"] or first["currency"]
        bare = not before.strip() and not after.strip(" \t.,!?…)")
        has_offer = PRICE_BEFORE.search(before) or PRICE_AFTER.match(after)

        if NOT_OFFER.search(clause) and not has_offer:
            continue
        if not (has_offer or (bare and (marked or invited))):
            continue

        value = amount_value(upper) * (scale_factor(scale) if scale else 1)
        if value > 0:
            yield value, surface, bool(marked)


def predict(messages):
    offers = []
    invited = False
    for message in messages:
        text = message["text"]
        if message["side"] is True:
            invited = bool(INVITE.search(text))
            continue
        if message["side"] is False:
            for clause in CLAUSE_BREAK.split(text):
                offers.extend(candidates(clause, invited))
            invited = False

    if not offers:
        return NONE

    # Compare colloquial “за 14” as thousands only when another buyer offer
    # already sets a plausible thousands scale. The submitted span stays literal.
    has_thousands = any(1_000 <= value < 1_000_000 for value, _, _ in offers)

    def comparison_key(offer):
        value, _, marked = offer
        return value * 1_000 if has_thousands and not marked and value < 100 else value

    return max(offers, key=comparison_key)[1]


def read_csv(path, labeled, *, unique_ids=True):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"chat_id", "vertical", "payload"} | ({"target"} if labeled else set())
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"{path}: missing required columns {required - set(reader.fieldnames or [])}")
        rows = list(reader)
    ids = [row["chat_id"] for row in rows]
    if not rows or any(not item for item in ids) or (unique_ids and len(set(ids)) != len(ids)):
        raise ValueError(f"{path}: expected nonempty, unique chat_id values")
    for row in rows:
        if row["vertical"] not in VERTICALS or (labeled and not row["target"]):
            raise ValueError(f"{path}: invalid vertical or target for chat {row['chat_id']}")
    return rows


def evaluate(rows, predictions):
    scores = []
    for vertical in VERTICALS:
        count = Counter()
        for row, prediction in zip(rows, predictions, strict=True):
            if row["vertical"] == vertical:
                target = row["target"]
                count["rows"] += 1
                count["P"] += prediction != NONE
                count["T"] += target != NONE
                count["C"] += prediction == target and target != NONE
        denominator = count["P"] + count["T"]
        score = 2 * count["C"] / denominator if denominator else 0.0
        scores.append(score)
        print(f"{vertical:<10} n={count['rows']:>5}  P={count['P']:>5}  "
              f"T={count['T']:>5}  C={count['C']:>5}  F1={score:.6f}")
    print(f"Macro-F1: {sum(scores) / len(VERTICALS):.6f}")


def write_answer(path, rows, predictions):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["chat_id", "target_price"])
        writer.writerows((row["chat_id"], pred) for row, pred in zip(rows, predictions, strict=True))
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["chat_id", "target_price"]:
            raise ValueError("Invalid submission header")
        actual = [(row["chat_id"], row["target_price"]) for row in reader]
    expected = [(row["chat_id"], pred) for row, pred in zip(rows, predictions, strict=True)]
    if actual != expected or any(not pred for _, pred in actual):
        raise ValueError("Submission failed CSV round-trip validation")
    print(f"{path}: {len(actual)} rows verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val", type=Path, help="Labeled validation CSV")
    parser.add_argument("--test", type=Path, help="Unlabeled test CSV")
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    args = parser.parse_args()
    if args.val is None and args.test is None:
        parser.error("provide --val, --test, or both")
    if args.test and args.output.resolve() in {
        path.resolve() for path in (args.val, args.test) if path
    }:
        parser.error("--output must differ from the input paths")

    csv.field_size_limit(sys.maxsize)
    if args.val:
        rows = read_csv(args.val, labeled=True)
        predictions = [predict(json.loads(row["payload"])) for row in rows]
        evaluate(rows, predictions)
    if args.test:
        rows = read_csv(args.test, labeled=False)
        predictions = [predict(json.loads(row["payload"])) for row in rows]
        write_answer(args.output, rows, predictions)


if __name__ == "__main__":
    main()
