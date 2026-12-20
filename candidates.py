"""Generate literal price spans and boundary alternatives."""
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal

import avito_price_baseline as base

DOTTED = r"[1-9][0-9]{0,2}(?:\.[0-9]{3})+(?:,[0-9]+)?"
SHORT_THOUSANDS = rf"т\.?(?:{base.SPACE}*р\.?)?"
SHORT_MILLIONS = r"мл\.?|мил\.?"
AMOUNT = re.compile(base.AMOUNT.pattern
                    .replace(base.NUMBER, rf"(?:{DOTTED}|{base.NUMBER})", 1)
                    .replace(base.SCALE, rf"{base.SCALE}|{SHORT_THOUSANDS}|{SHORT_MILLIONS}", 1), re.I)
CLAUSE_BREAK = re.compile(r"[\n;!?]+|(?<=\.)(?=\s+[А-ЯЁA-Z]|$)")
ROLE_CUES = {
    "right_rejects_price": (2, r"^\W*(?:(?:мне|для меня|это|очень|слишком)\s+){0,4}"
                               r"(?:дорог\w*|дороговат\w*|не\s+(?:потян\w*|подойд\w*|готов\w*|устро\w*))\b"),
    "left_refuses_price": (1, r"\bне\s+(?:готов\w*|смогу|могу|возьму|куплю)\s*(?:за|по)?\W*$"),
    "right_asks_what_price_covers": (2, r"^\W*(?:это\s+)?(?:за\s+(?:какую|что|сколько)|"
                                    r"за\s+(?:час|сутки|достав\w*)|с\s+доставкой)\b"),
    "right_mentions_other_offer": (2, r"^\W*(?:(?:мне|уже|другие)\s+){0,3}"
                                     r"(?:предложил\w*|наш[её]л\w*|нашла|нашли|видел\w*)\b"),
    "left_marks_budget": (1, r"\b(?:бюджет|потолок|максимум|рассчитываю на|хотелось бы в)\W*$"),
    "right_marks_limit": (2, r"^\W*(?:(?:это|мой)\s+)?(?:потолок|максимум|край)\b"),
    "right_accepts_price": (2, r"^\W*(?:и\s+)?(?:заберу|возьму|закажу|оплачу|договорились)\b"),
}
ROLE_CUES = {name: (side, re.compile(pattern)) for name, (side, pattern) in ROLE_CUES.items()}
LEFT_OFFER = re.compile(
    r'\b(?:возьм[уы]|забер[уы]|купл[юя]|оплачу|дам|заплачу|предлагаю|предложить|'
    r'(?:взять|забрать|купить)(?=\s+за)|готов[аы]?|могу\s+(?:взять|забрать|купить|дать|заплатить))'
    r'(?:\s+(?:вам|сразу|за|по|ровно|сегодня|наличными)){0,3}\W*$', re.I)
RIGHT_OFFER = re.compile(r'^\W*(?:(?:и|сразу|сегодня|бы)\s+){0,3}(?:возьму|заберу|куплю|оплачу|заплачу)\b', re.I)
CEILING = re.compile(r'\b(?:максимум|потолок|не\s+(?:больше|выше|дороже|более))\b')
COST = r'(?:ремонт\w*|покраск\w*|расточк\w*|доставк\w*|пересылк\w*|доплат\w*|скидк\w*|комисси\w*)'
COST_BEFORE = re.compile(rf'\b{COST}(?:\s+(?:будет|стоит|обойд[её]тся|получается|мне|около|минимум|за|на|от|до|в|это)){{0,5}}\W*$')
COST_AFTER = re.compile(rf'^\W*(?:(?:за|на|только)\s+){{0,2}}{COST}\b')
LEFT_QUOTE = re.compile(r'\b(?:на\s+авито|в\s+объявлении|у\s+вас|у\s+других|предлагают|предложили|стоит\s+у\s+других|оценива\w*)\b')
RIGHT_REFUSAL = re.compile(r'^\W*(?:(?:мне|для\s+меня|это|очень|слишком)\s+){0,4}(?:дорог\w*|не\s+(?:готов\w*|потян\w*|устро\w*))\b')
LEFT_REFUSAL = re.compile(r'\bне\s+(?:готов\w*|возьму|куплю|могу|заберу)(?:\s+за)?\W*$')
TARGET_BUDGET = re.compile(r'\b(?:бюджет|рассчитыва\w*|укладыва\w*|уложиться)\b')
OFFER_QUESTION = re.compile(r'^\W*(?:отдадите|продадите|договоримся|согласны|рассмотрите)\b')
BUDGET = re.compile(r'^Бюджет на услугу (от|до):[^\S\n]*\n[^\S\n]*(?P<value>[^\r\n]+)',re.I|re.M)


def amount_value(match, unit):
    digits = match["number"]
    value = Decimal(digits.replace(".", "").replace(",", ".")) if digits and re.fullmatch(DOTTED, digits) else base.amount_value(match)
    if unit and re.fullmatch(SHORT_MILLIONS, unit, re.I):
        return value * 1_000_000
    return value * (base.scale_factor(unit) if unit else 1)


def candidate_ends(clause, match):
    ends = {match.end(): "full"}
    if clause[match.end() - 1] == ".":
        ends[match.end() - 1] = "trimmed_dot"
    if match["currency"] and (match["scale"] or match["number"]):
        ends.setdefault(match.end("scale" if match["scale"] else "number"), "without_currency")
    if match["scale"] and match["number"]:
        ends.setdefault(match.end("number"), "number_only")
    scale = match["scale"] or ""
    if re.fullmatch(SHORT_THOUSANDS, scale, re.I):
        ends.setdefault(match.start("scale") + re.match(r"т\.?", scale, re.I).end(), "without_currency")
    for end in list(ends):
        if clause[end - 1] == ".":
            ends.setdefault(end - 1, "trimmed_dot")
    return ends


@dataclass
class Candidate:
    chat: int
    occurrence: tuple
    surface: str
    context: tuple
    features: dict
    range_fields: dict
    exact: bool


def range_fields(previous_left, after, previous_features):
    envelope = previous_left[-27:] + ' ' + after[:25]
    return {
        'range_bid': bool(LEFT_OFFER.search(previous_left) or RIGHT_OFFER.search(after)),
        'range_context_budget': bool(TARGET_BUDGET.search(envelope) or CEILING.search(envelope)),
        'range_cost': bool(COST_BEFORE.search(previous_left) or COST_AFTER.search(after)),
        'range_reference': bool(LEFT_QUOTE.search(previous_left[-34:])),
        'range_left_price': previous_features['offer_before'],
        'range_right_price': bool(OFFER_QUESTION.search(after)),
        'range_refusal': bool(LEFT_REFUSAL.search(previous_left) or RIGHT_REFUSAL.search(after)),
    }


def collect(rows):
    batches = []
    for chat, row in enumerate(rows):
        batches.append(batch := [])
        seller = ""
        for msg, message in enumerate(json.loads(row["payload"])):
            if message["side"] is True:
                seller = message["text"]
                continue
            if message["side"] is not False:
                continue
            for cid, clause in enumerate(CLAUSE_BREAK.split(message["text"])):
                matches = list(AMOUNT.finditer(clause))
                previous_full = None
                for pos, match in enumerate(matches):
                    unit = match["scale"] or match["word_scale"]
                    prior = matches[pos-1] if pos else None
                    following = matches[pos+1] if pos+1 < len(matches) else None
                    upper = prior is not None and bool(base.RANGE_JOIN.fullmatch(clause[prior.end():match.start()]))
                    lower = following is not None and not upper and bool(base.RANGE_JOIN.fullmatch(clause[match.end():following.start()]))
                    if upper and not unit:
                        unit = prior["scale"] or prior["word_scale"]
                    amount = amount_value(match, unit)
                    if amount <= 0:
                        continue
                    start = match.start()
                    before = clause[:start]
                    inherited = {}
                    for i, (end, form) in enumerate(sorted(candidate_ends(clause, match).items(), reverse=True)):
                        surface, after = clause[start:end], clause[end:]
                        context = (seller[-100:].casefold() + " продавец_конец " + before[-90:].casefold() +
                                   " сумма " + after[:90].casefold(), before[-45:].casefold(), after[:45].casefold())
                        features = {
                            "vertical": row["vertical"], "form": form,
                            "unit": unit.lower().rstrip(".") if unit else "",
                            "currency": (match["currency"] or "").lower().rstrip("."),
                            "order_of_magnitude": str(amount.adjusted()), "range_upper": upper,
                            "range_lower": lower, "offer_before": bool(base.PRICE_BEFORE.search(before)),
                            "offer_after": bool(base.PRICE_AFTER.match(after)),
                            "excluded_before": bool(base.NOT_PRICE_BEFORE.search(before)),
                            "excluded_after": bool(base.NOT_PRICE_AFTER.match(after)),
                            "buyer_only_amount": not before.strip() and not after.strip(" .,)"),
                            "seller_requests_offer": bool(base.INVITE.search(seller)),
                            "abbreviated_number": bool(re.search(r"[,.]", match["number"] or "")),
                        }
                        features.update({key: bool(pattern.search(context[side])) for key,(side,pattern) in ROLE_CUES.items()})
                        if i == 0:
                            if upper and previous_full and previous_full.features['range_lower']:
                                inherited = range_fields(previous_full.context[1], context[2], previous_full.features)
                            previous_full = Candidate(chat, (msg,cid,start), surface, context, features,
                                                      inherited, row.get("target") == surface)
                            batch.append(previous_full)
                        else:
                            batch.append(Candidate(chat, (msg,cid,start), surface, context, features,
                                                   inherited, row.get("target") == surface))
    return batches


def structured_budget(row):
    for message in json.loads(row["payload"]):
        if message["side"] is not False:
            continue
        limits = {m[1].casefold(): m['value'].strip() for m in BUDGET.finditer(message["text"])}
        if not {'от','до'} <= limits.keys():
            continue
        a,b = limits['от'],limits['до']
        bounds = [AMOUNT.fullmatch(text) for text in (a,b)]
        if all(bounds):
            low,high = [amount_value(m,m['scale'] or m['word_scale']) for m in bounds]
            if 0 < low < high:
                return a,b
    return None


SPACE = base.SPACE
SCALE = (r'тысяч(?:а|и|у)?|тысч|тыщ|тыс\.?|сот(?:ня|ни|ню|ен)|'
         r'миллион(?:а|ов)?|мильон(?:а|ов)?|лям(?:а|ов)?|млн\.?|мил\.?|[кkмт]\.?')
CURRENCY = r'руб(?:лей|ля|ль)?\.?|рэ|р\.?|₽|дирхам(?:ов)?'
RIGHT_SCALE = re.compile(rf'{SPACE}*(?P<unit>{SCALE})(?!\w)', re.I)
RIGHT_CURRENCY = re.compile(rf'{SPACE}*(?P<unit>{CURRENCY})(?!\w)', re.I)
COMBINED_UNIT = re.compile(rf'{SPACE}*(?:мр|тр)(?!\w)', re.I)
LEFT_SCALE = re.compile(rf'\b(?:тысяч(?:а|и|у)?|тыс\.?|миллион(?:а|ов)?|мил\.?|лям(?:а|ов)?|млн\.?){SPACE}+$', re.I)
PREPOSITION = re.compile(r'\s+к\s+(?:вечеру|утру|обеду|ночи|завтра|апрел[юя]|ма[юя])\b', re.I)


def window_spans(clause, start):
    match = AMOUNT.match(clause, start)
    if match is None or match['number'] is None or match['number'].startswith('0'):
        return set()
    end = match.end('number')
    options = {(start, end)}
    right = RIGHT_SCALE.match(clause, end)
    compact = COMBINED_UNIT.match(clause, end)
    currency_starts = [end]
    if compact:
        options.add((start, compact.end()))
    if right and not PREPOSITION.match(clause, end):
        options.add((start, right.end()))
        currency_starts.append(right.end())
    else:
        prefix = LEFT_SCALE.search(clause[:start])
        if prefix and not clause[:prefix.start()].rstrip().endswith(tuple('0123456789')):
            options.add((prefix.start(), end))
            currency = RIGHT_CURRENCY.match(clause, end)
            if currency:
                options.add((prefix.start(), currency.end()))
    for point in currency_starts:
        currency = RIGHT_CURRENCY.match(clause, point)
        if currency:
            options.add((start, currency.end()))
    options.update((a,b-1) for a,b in list(options) if clause[b-1] == '.')
    return options


@dataclass(frozen=True)
class Option:
    start: int
    anchor: int
    text: str
    left: str
    right: str
    vertical: str
    form: str

    def features(self):
        return {
            'vertical': self.vertical,
            'position': 'left_extended' if self.start < self.anchor else 'anchored',
            'shape': ''.join('D' if c.isdigit() else c.lower() for c in self.text),
            'base_form': self.form, 'length': min(len(self.text), 30),
            'has_letters': any(c.isalpha() for c in self.text),
            'has_alnum_suffix': bool(self.text and self.text[-1].isalpha()),
            'ends_dot': self.text.endswith('.'), 'next_char': self.right.lstrip()[:1],
            'previous_char': self.left.rstrip()[-1:],
        }


def options_by_occurrence(rows, batches):
    output = []
    for row,batch in zip(rows,batches,strict=True):
        groups = defaultdict(list)
        for candidate in batch:
            groups[candidate.occurrence].append(candidate)
        clauses = {i: CLAUSE_BREAK.split(m['text']) for i,m in enumerate(json.loads(row['payload']))
                   if m['side'] is False}
        prepared = {}
        for (msg,cid,start), items in groups.items():
            text = clauses[msg][cid]
            old = {(start,start+len(c.surface)): c.features['form'] for c in items}
            spans = sorted(set(old) | window_spans(text,start))
            prepared[msg,cid,start] = [
                Option(a,start,text[a:b],text[max(0,a-35):a],text[b:b+35],row['vertical'],
                       old.get((a,b),'window_only')) for a,b in spans
            ]
        output.append(prepared)
    return output
