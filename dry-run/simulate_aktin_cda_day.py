#!/usr/bin/env python3
"""Generate a dependency-free, synthetic one-day AKTIN CDA transmission log.

Each CSV row is the complete record state that should be encoded in one CDA
and sent at ``update_ts``.  Rows are sorted globally by ``update_ts``.

Default simulation behaviour
----------------------------
* 100 synthetic encounters arrive during one calendar day.
* The hourly arrival curve approximates the supplied emergency-department
  figure: few encounters overnight, a morning rise, and a broad daytime peak.
* MTS categories 1-4 are represented as red/orange/yellow/green and are
  allocated in approximately the supplied proportions.  Blue and untriaged
  cases are deliberately omitted and the four requested categories are
  renormalised.
* Admission normally precedes triage.  In a configurable small proportion of
  encounters (default: 5%), the recorded triage timestamp is exactly one
  minute before admission to represent registration/documentation ordering.
  Physician contact and discharge nevertheless remain after admission.
* While an encounter remains in the ED, a full CDA snapshot is scheduled every
  five minutes.
* Five additional snapshots are placed at random times before the end of the
  day.  The first four introduce or correct realistic record changes; the
  fifth restores the canonical state available at that time.
* Triage, physician-contact, and discharge fields are initially empty and only
  appear after the corresponding event plus a small documentation delay.

The data are entirely synthetic and contain no real patient information.
Only Python's standard library is used.

Example
-------
python simulate_aktin_cda_day.py \
    --date 2026-10-01 \
    --hospital-id AKTIN_SIM_001 \
    --output aktin_cda_day.csv \
    --seed 20260918
"""

import argparse
import csv
import random
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Set, Tuple


CSV_FIELDS: Tuple[str, ...] = (
    "hospital_id",
    "a_encounter_num",
    "patient_num",
    "triage",
    "triagesystem",
    "aufnahme_ts",
    "entlassung_ts",
    "triage_ts",
    "start_arztkontakt_ts",
    "update_ts",
    "birth_date",
    "therapy_start_ts",
    "therapy_end_ts",
    "end_arztkontakt_ts",
    "patient_first_name",
    "patient_last_name",
    "insurance_name",
    "transport_method",
)

# Approximate values read from the supplied hourly plot.  They are used only
# as relative weights and are normalised to the requested number of cases.
HOURLY_ARRIVAL_WEIGHTS: Tuple[int, ...] = (
    50, 40, 31, 26, 23, 24, 29, 50,
    95, 138, 166, 172, 169, 159, 150, 144,
    144, 140, 135, 125, 115, 100, 84, 68,
)

# Counts in the supplied MTS plot for levels 1-4.  MTS 5 (blue) and records
# without a triage category are excluded as requested, then renormalised.
TRIAGE_WEIGHTS: Mapping[str, int] = {
    "red": 23_914,
    "orange": 142_861,
    "yellow": 555_869,
    "green": 694_455,
}
TRIAGE_ORDER: Tuple[str, ...] = ("red", "orange", "yellow", "green")

# Values are (minimum, maximum, mode), in minutes, for random.triangular().
# They are deliberately simple operational assumptions rather than estimates
# of clinical outcomes.
TRIAGE_PROFILES: Mapping[str, Mapping[str, Tuple[float, float, float]]] = {
    "red": {
        "triage_delay": (0.0, 3.0, 0.5),
        "doctor_after_triage": (0.0, 4.0, 0.5),
        "doctor_to_discharge": (120.0, 480.0, 260.0),
    },
    "orange": {
        "triage_delay": (1.0, 8.0, 3.0),
        "doctor_after_triage": (2.0, 18.0, 8.0),
        "doctor_to_discharge": (90.0, 360.0, 210.0),
    },
    "yellow": {
        "triage_delay": (2.0, 12.0, 6.0),
        "doctor_after_triage": (10.0, 60.0, 30.0),
        "doctor_to_discharge": (60.0, 300.0, 150.0),
    },
    "green": {
        "triage_delay": (3.0, 20.0, 8.0),
        "doctor_after_triage": (25.0, 120.0, 55.0),
        "doctor_to_discharge": (30.0, 210.0, 90.0),
    },
}


@dataclass(frozen=True)
class Encounter:
    """Canonical synthetic encounter and documentation-availability times."""

    hospital_id: str
    encounter_num: str
    patient_num: str
    triage: str
    admission: datetime
    triage_time: datetime
    triage_available: datetime
    doctor_time: datetime
    doctor_available: datetime
    discharge_time: datetime
    discharge_available: datetime


def format_timestamp(value: Optional[datetime]) -> str:
    """Return a second-resolution ISO-8601 local timestamp or an empty field."""

    if value is None:
        return ""
    return value.replace(microsecond=0).isoformat(timespec="seconds")


def parse_timestamp(value: str) -> datetime:
    return datetime.fromisoformat(value)


def largest_remainder_counts(weights: Sequence[float], total: int) -> List[int]:
    """Allocate exactly ``total`` items while preserving relative weights."""

    if total < 0:
        raise ValueError("total must be non-negative")
    if not weights or any(weight < 0 for weight in weights):
        raise ValueError("weights must be a non-empty sequence of non-negative values")
    weight_sum = float(sum(weights))
    if weight_sum <= 0:
        raise ValueError("at least one weight must be positive")

    exact = [total * float(weight) / weight_sum for weight in weights]
    counts = [int(value) for value in exact]
    remaining = total - sum(counts)
    order = sorted(
        range(len(weights)),
        key=lambda index: (exact[index] - counts[index], weights[index], -index),
        reverse=True,
    )
    for index in order[:remaining]:
        counts[index] += 1
    return counts


def triangular_timedelta(
    rng: random.Random,
    parameters: Tuple[float, float, float],
) -> timedelta:
    low, high, mode = parameters
    seconds = max(0, int(round(rng.triangular(low, high, mode) * 60.0)))
    return timedelta(seconds=seconds)


def generate_arrivals(
    day_start: datetime,
    patient_count: int,
    rng: random.Random,
) -> Tuple[List[datetime], List[int]]:
    """Create arrivals with exact normalised per-hour counts."""

    hourly_counts = largest_remainder_counts(HOURLY_ARRIVAL_WEIGHTS, patient_count)
    arrivals: List[datetime] = []
    for hour, count in enumerate(hourly_counts):
        # Preserve at least five minutes after the final arrival so that five
        # additional update timestamps can always be generated on the same day.
        last_second = 3_599 if hour < 23 else 3_299
        for _ in range(count):
            arrivals.append(
                day_start
                + timedelta(hours=hour, seconds=rng.randint(0, last_second))
            )
    arrivals.sort()
    return arrivals, hourly_counts


def generate_triage_labels(patient_count: int, rng: random.Random) -> List[str]:
    counts = largest_remainder_counts(
        [TRIAGE_WEIGHTS[label] for label in TRIAGE_ORDER],
        patient_count,
    )
    labels: List[str] = []
    for label, count in zip(TRIAGE_ORDER, counts):
        labels.extend([label] * count)
    rng.shuffle(labels)
    return labels


def build_encounters(
    hospital_id: str,
    day_start: datetime,
    patient_count: int,
    pre_admission_triage_rate: float,
    rng: random.Random,
) -> Tuple[List[Encounter], List[int]]:
    arrivals, hourly_counts = generate_arrivals(day_start, patient_count, rng)
    triage_labels = generate_triage_labels(patient_count, rng)

    eligible_edge_cases = [
        index
        for index, admission in enumerate(arrivals)
        if admission >= day_start + timedelta(minutes=1)
    ]
    edge_case_count = min(
        len(eligible_edge_cases),
        int(round(patient_count * pre_admission_triage_rate)),
    )
    pre_admission_triage_indices = set(
        rng.sample(eligible_edge_cases, edge_case_count)
    )

    encounters: List[Encounter] = []
    for sequence, (admission, triage_label) in enumerate(
        zip(arrivals, triage_labels),
        start=1,
    ):
        profile = TRIAGE_PROFILES[triage_label]
        if sequence - 1 in pre_admission_triage_indices:
            triage_time = admission - timedelta(minutes=1)
        else:
            triage_time = admission + triangular_timedelta(
                rng, profile["triage_delay"]
            )
        doctor_time = max(
            admission,
            triage_time
            + triangular_timedelta(rng, profile["doctor_after_triage"]),
        )
        discharge_time = doctor_time + triangular_timedelta(
            rng, profile["doctor_to_discharge"]
        )

        # Small lags model availability rather than event occurrence.  Thus a
        # timestamp can describe an earlier clinical event while only becoming
        # visible in a later CDA snapshot.
        triage_available = max(
            admission,
            triage_time + triangular_timedelta(rng, (0.0, 12.0, 2.0)),
        )
        doctor_available = doctor_time + triangular_timedelta(
            rng, (0.0, 20.0, 4.0)
        )
        discharge_available = discharge_time + triangular_timedelta(
            rng, (1.0, 45.0, 8.0)
        )

        encounters.append(
            Encounter(
                hospital_id=hospital_id,
                encounter_num=f"A{sequence:06d}",
                patient_num=f"P{sequence:06d}",
                triage=triage_label,
                admission=admission,
                triage_time=triage_time,
                triage_available=triage_available,
                doctor_time=doctor_time,
                doctor_available=doctor_available,
                discharge_time=discharge_time,
                discharge_available=discharge_available,
            )
        )
    return encounters, hourly_counts


def canonical_snapshot(encounter: Encounter, update_time: datetime) -> Dict[str, str]:
    """Return what the source record canonically contains at ``update_time``."""

    triage_visible = update_time >= encounter.triage_available
    doctor_visible = update_time >= encounter.doctor_available
    discharge_visible = update_time >= encounter.discharge_available

    return {
        "hospital_id": encounter.hospital_id,
        "a_encounter_num": encounter.encounter_num,
        "patient_num": encounter.patient_num,
        "triage": encounter.triage if triage_visible else "",
        "triagesystem": "MTS" if triage_visible else "",
        "aufnahme_ts": format_timestamp(encounter.admission),
        "entlassung_ts": (
            format_timestamp(encounter.discharge_time) if discharge_visible else ""
        ),
        "triage_ts": format_timestamp(encounter.triage_time) if triage_visible else "",
        "start_arztkontakt_ts": (
            format_timestamp(encounter.doctor_time) if doctor_visible else ""
        ),
        "update_ts": format_timestamp(update_time),
    }


def with_overrides(
    base: Mapping[str, str],
    overrides: Mapping[str, str],
) -> Dict[str, str]:
    result = dict(base)
    result.update(overrides)
    return result


def timestamp_bounds(
    field: str,
    encounter: Encounter,
    update_time: datetime,
    day_start: datetime,
) -> Tuple[datetime, datetime]:
    """Bounds that keep a corrected timestamp clinically interpretable."""

    if field == "aufnahme_ts":
        return day_start, min(
            max(encounter.admission, encounter.triage_time),
            update_time,
        )
    if field == "triage_ts":
        return (
            encounter.admission - timedelta(minutes=1),
            min(encounter.doctor_time, update_time),
        )
    if field == "start_arztkontakt_ts":
        return encounter.triage_time, min(encounter.discharge_time, update_time)
    if field == "entlassung_ts":
        return encounter.doctor_time, update_time
    raise ValueError(f"unsupported timestamp field: {field}")


def different_triage(current: str, rng: random.Random) -> str:
    choices = [label for label in TRIAGE_ORDER if label != current]
    return rng.choice(choices)


def mutate_overrides(
    encounter: Encounter,
    base: Mapping[str, str],
    overrides: MutableMapping[str, str],
    update_time: datetime,
    day_start: datetime,
    rng: random.Random,
    forced_action: Optional[str] = None,
) -> str:
    """Apply one visible correction/revision and return its internal label."""

    action_pool = (
        "triage_revision",
        "timestamp_correction",
        "empty_field",
        "restore_field",
    )
    if forced_action is not None:
        action_order = [forced_action] + [
            action for action in action_pool if action != forced_action
        ]
    else:
        action_order = list(action_pool)
        rng.shuffle(action_order)

    before = with_overrides(base, overrides)

    for action in action_order:
        candidate = dict(overrides)

        if action == "triage_revision":
            current = with_overrides(base, candidate)
            if not current["triage"]:
                continue
            candidate["triage"] = different_triage(current["triage"], rng)

        elif action == "timestamp_correction":
            current = with_overrides(base, candidate)
            timestamp_fields = [
                field
                for field in (
                    "aufnahme_ts",
                    "triage_ts",
                    "start_arztkontakt_ts",
                    "entlassung_ts",
                )
                if current[field]
            ]
            rng.shuffle(timestamp_fields)
            changed = False
            for field in timestamp_fields:
                value = parse_timestamp(current[field])
                lower, upper = timestamp_bounds(
                    field, encounter, update_time, day_start
                )
                deltas = [
                    timedelta(minutes=minutes)
                    for minutes in range(-15, 16)
                    if minutes != 0
                ]
                rng.shuffle(deltas)
                for delta in deltas:
                    revised = min(max(value + delta, lower), upper)
                    revised_text = format_timestamp(revised)
                    if revised_text != current[field]:
                        candidate[field] = revised_text
                        changed = True
                        break
                if changed:
                    break
            if not changed:
                continue

        elif action == "empty_field":
            current = with_overrides(base, candidate)
            groups: List[Tuple[str, ...]] = []
            if current["triage"] or current["triage_ts"]:
                groups.append(("triage", "triagesystem", "triage_ts"))
            if current["start_arztkontakt_ts"]:
                groups.append(("start_arztkontakt_ts",))
            if current["entlassung_ts"]:
                groups.append(("entlassung_ts",))
            if not groups:
                # Keep the encounter identity intact; alter the admission time
                # instead when no optional field is visible yet.
                continue
            group = rng.choice(groups)
            for field in group:
                candidate[field] = ""

        elif action == "restore_field":
            changed_keys = [
                key
                for key, value in candidate.items()
                if value != base.get(key, "")
            ]
            if not changed_keys:
                continue
            selected = rng.choice(changed_keys)
            if selected in {"triage", "triagesystem", "triage_ts"}:
                for field in ("triage", "triagesystem", "triage_ts"):
                    candidate.pop(field, None)
            else:
                candidate.pop(selected, None)

        after = with_overrides(base, candidate)
        if after != before:
            overrides.clear()
            overrides.update(candidate)
            return action

    # A visible admission time is always present.  This fallback guarantees a
    # real change even in an extremely early snapshot.
    current = with_overrides(base, overrides)
    value = parse_timestamp(current["aufnahme_ts"])
    lower, upper = timestamp_bounds(
        "aufnahme_ts", encounter, update_time, day_start
    )
    alternatives = [
        min(max(value + timedelta(minutes=delta), lower), upper)
        for delta in (-2, -1, 1, 2)
    ]
    alternatives = [
        candidate
        for candidate in alternatives
        if format_timestamp(candidate) != current["aufnahme_ts"]
    ]
    if not alternatives:
        raise RuntimeError("could not create a distinct synthetic revision")
    overrides["aufnahme_ts"] = format_timestamp(rng.choice(alternatives))
    return "timestamp_correction"


def active_update_times(
    encounter: Encounter,
    day_end: datetime,
    interval_minutes: int,
) -> List[datetime]:
    stop = min(encounter.discharge_time, day_end)
    result: List[datetime] = []
    current = encounter.admission
    interval = timedelta(minutes=interval_minutes)
    while current < day_end and current <= stop:
        result.append(current.replace(microsecond=0))
        current += interval
    return result


def choose_unique_second(
    rng: random.Random,
    low: datetime,
    high: datetime,
    excluded: Set[datetime],
) -> datetime:
    """Choose a whole-second timestamp in the inclusive interval."""

    low = low.replace(microsecond=0)
    high = high.replace(microsecond=0)
    span = int((high - low).total_seconds())
    if span < 0:
        raise ValueError("empty timestamp interval")
    for _ in range(10_000):
        candidate = low + timedelta(seconds=rng.randint(0, span))
        if candidate not in excluded:
            return candidate
    raise RuntimeError("could not select a unique random update timestamp")


def additional_update_times(
    encounter: Encounter,
    day_end: datetime,
    update_count: int,
    excluded: Iterable[datetime],
    rng: random.Random,
) -> List[datetime]:
    """Place additional random snapshots across the rest of the calendar day."""

    if update_count <= 0:
        return []

    excluded_set = set(excluded)
    latest = day_end - timedelta(seconds=1)
    earliest = encounter.admission + timedelta(seconds=1)

    # Prefer to start after triage has become visible, but retain enough room
    # for all requested timestamps for very late arrivals.
    latest_possible_start = latest - timedelta(seconds=update_count)
    earliest = max(
        earliest,
        min(encounter.triage_available, latest_possible_start),
    ).replace(microsecond=0)

    # The final random update occurs in the final 30% of the available window.
    # If discharge documentation is available that day, it also occurs after
    # that point so the clean final snapshot includes the discharge value.
    available_seconds = max(0, int((latest - earliest).total_seconds()))
    final_low = earliest + timedelta(
        seconds=max(update_count - 1, int(available_seconds * 0.70))
    )
    if encounter.discharge_available <= latest:
        final_low = max(final_low, encounter.discharge_available)
    final_low = min(final_low, latest)

    final_time = choose_unique_second(
        rng, final_low, latest, excluded_set
    )
    excluded_set.add(final_time)

    earlier: List[datetime] = []
    earlier_high = final_time - timedelta(seconds=1)
    for _ in range(update_count - 1):
        selected = choose_unique_second(
            rng,
            earliest,
            earlier_high,
            excluded_set,
        )
        earlier.append(selected)
        excluded_set.add(selected)

    return sorted(earlier) + [final_time]


def simulate_encounter_rows(
    encounter: Encounter,
    encounter_index: int,
    day_start: datetime,
    day_end: datetime,
    interval_minutes: int,
    additional_updates: int,
    rng: random.Random,
) -> Tuple[List[Dict[str, str]], Counter]:
    active_times = active_update_times(
        encounter, day_end, interval_minutes
    )
    extra_times = additional_update_times(
        encounter,
        day_end,
        additional_updates,
        active_times,
        rng,
    )
    revision_number = {
        update_time: index
        for index, update_time in enumerate(extra_times, start=1)
    }
    schedule = sorted(set(active_times).union(extra_times))

    rows: List[Dict[str, str]] = []
    overrides: Dict[str, str] = {}
    actions: Counter = Counter()

    for update_time in schedule:
        base = canonical_snapshot(encounter, update_time)
        revision_index = revision_number.get(update_time)
        if revision_index is not None:
            if revision_index == additional_updates:
                overrides.clear()
                actions["final_correction"] += 1
            else:
                # Guarantee that the complete file contains at least one
                # triage revision, one timestamp correction, and one temporary
                # empty-field episode, while all other actions remain random.
                forced_action: Optional[str] = None
                if encounter_index == 1 and revision_index == 1:
                    forced_action = "triage_revision"
                elif encounter_index == 2 and revision_index == 1:
                    forced_action = "timestamp_correction"
                elif encounter_index == 3 and revision_index == 1:
                    forced_action = "empty_field"

                action = mutate_overrides(
                    encounter=encounter,
                    base=base,
                    overrides=overrides,
                    update_time=update_time,
                    day_start=day_start,
                    rng=rng,
                    forced_action=forced_action,
                )
                actions[action] += 1

        row = with_overrides(base, overrides)
        row["birth_date"] = date(
            encounter.admission.year - 18 - encounter_index % 73, 1, 1
        ).isoformat()
        row["therapy_start_ts"] = row["start_arztkontakt_ts"]
        row["therapy_end_ts"] = row["entlassung_ts"]
        row["end_arztkontakt_ts"] = row["entlassung_ts"]
        row["patient_first_name"] = "Testpatient"
        row["patient_last_name"] = encounter.patient_num
        row["insurance_name"] = "Testkrankenkasse"
        row["transport_method"] = str(1 + (encounter_index - 1) % 4)
        rows.append({field: row[field] for field in CSV_FIELDS})

    return rows, actions


def validate_rows(
    rows: Sequence[Mapping[str, str]],
    encounters: Sequence[Encounter],
    day_start: datetime,
    day_end: datetime,
) -> None:
    if not rows:
        raise RuntimeError("simulation produced no rows")
    if list(rows[0].keys()) != list(CSV_FIELDS):
        raise RuntimeError("CSV field order changed unexpectedly")

    seen_encounters = {row["a_encounter_num"] for row in rows}
    expected_encounters = {encounter.encounter_num for encounter in encounters}
    if seen_encounters != expected_encounters:
        raise RuntimeError("not every encounter is represented in the output")

    for encounter in encounters:
        if encounter.discharge_time <= encounter.admission:
            raise RuntimeError("discharge must be after admission")
        if encounter.doctor_time < max(
            encounter.admission, encounter.triage_time
        ):
            raise RuntimeError(
                "physician contact must follow both admission and triage"
            )
        if encounter.triage_time < encounter.admission and (
            encounter.admission - encounter.triage_time
            != timedelta(minutes=1)
        ):
            raise RuntimeError(
                "pre-admission triage may lead admission by exactly one minute"
            )

    previous: Optional[Tuple[datetime, str]] = None
    seen_keys: Set[Tuple[str, str]] = set()
    for row in rows:
        if set(row.keys()) != set(CSV_FIELDS):
            raise RuntimeError("a row does not have exactly the requested fields")
        update_time = parse_timestamp(row["update_ts"])
        if not (day_start <= update_time < day_end):
            raise RuntimeError("an update falls outside the one-day window")
        order_key = (update_time, row["a_encounter_num"])
        if previous is not None and order_key < previous:
            raise RuntimeError("rows are not globally time-sorted")
        previous = order_key

        unique_key = (row["a_encounter_num"], row["update_ts"])
        if unique_key in seen_keys:
            raise RuntimeError("duplicate update timestamp within an encounter")
        seen_keys.add(unique_key)

        if row["triage"] and row["triage"] not in TRIAGE_ORDER:
            raise RuntimeError("unexpected triage value")
        if bool(row["triage"]) != bool(row["triagesystem"]):
            raise RuntimeError("triage and triagesystem must appear together")


def write_csv(rows: Sequence[Mapping[str, str]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def parse_arguments(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a synthetic one-day AKTIN CDA snapshot transmission log."
        )
    )
    parser.add_argument(
        "--date",
        default=date.today().isoformat(),
        help="simulation date in YYYY-MM-DD format (default: today)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("aktin_cda_day.csv"),
        help="output CSV path (default: aktin_cda_day.csv)",
    )
    parser.add_argument(
        "--hospital-id",
        default="AKTIN_SIM_001",
        help="synthetic hospital identifier",
    )
    parser.add_argument(
        "--patients",
        type=int,
        default=100,
        help="number of synthetic encounters (default: 100)",
    )
    parser.add_argument(
        "--interval-minutes",
        type=int,
        default=5,
        help="CDA interval while treatment is active (default: 5)",
    )
    parser.add_argument(
        "--additional-updates",
        type=int,
        default=5,
        help="additional random updates per encounter (default: 5)",
    )
    parser.add_argument(
        "--pre-admission-triage-rate",
        type=float,
        default=0.05,
        help=(
            "share of cases with triage exactly one minute before admission "
            "(default: 0.05)"
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20_260_918,
        help="random seed for reproducible output (default: 20260918)",
    )
    args = parser.parse_args(argv)

    try:
        args.simulation_date = date.fromisoformat(args.date)
    except ValueError:
        parser.error("--date must use YYYY-MM-DD")
    if args.patients <= 0:
        parser.error("--patients must be positive")
    if args.interval_minutes <= 0:
        parser.error("--interval-minutes must be positive")
    if args.additional_updates < 2:
        parser.error("--additional-updates must be at least 2")
    if not 0.0 <= args.pre_admission_triage_rate <= 1.0:
        parser.error("--pre-admission-triage-rate must be between 0 and 1")
    if not args.hospital_id.strip():
        parser.error("--hospital-id must not be empty")
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_arguments(argv)
    rng = random.Random(args.seed)
    day_start = datetime.combine(args.simulation_date, time.min)
    day_end = day_start + timedelta(days=1)

    encounters, hourly_counts = build_encounters(
        hospital_id=args.hospital_id,
        day_start=day_start,
        patient_count=args.patients,
        pre_admission_triage_rate=args.pre_admission_triage_rate,
        rng=rng,
    )

    all_rows: List[Dict[str, str]] = []
    action_counts: Counter = Counter()
    for encounter_index, encounter in enumerate(encounters, start=1):
        encounter_rows, encounter_actions = simulate_encounter_rows(
            encounter=encounter,
            encounter_index=encounter_index,
            day_start=day_start,
            day_end=day_end,
            interval_minutes=args.interval_minutes,
            additional_updates=args.additional_updates,
            rng=rng,
        )
        all_rows.extend(encounter_rows)
        action_counts.update(encounter_actions)

    all_rows.sort(
        key=lambda row: (
            parse_timestamp(row["update_ts"]),
            row["a_encounter_num"],
        )
    )
    validate_rows(all_rows, encounters, day_start, day_end)

    for required_action in (
        "triage_revision",
        "timestamp_correction",
        "empty_field",
        "final_correction",
    ):
        if action_counts[required_action] <= 0:
            raise RuntimeError(
                f"required synthetic action was not generated: {required_action}"
            )

    write_csv(all_rows, args.output)

    triage_counts = Counter(encounter.triage for encounter in encounters)
    blank_field_rows = sum(
        1
        for row in all_rows
        if any(
            not row[field]
            for field in (
                "triage",
                "triage_ts",
                "start_arztkontakt_ts",
                "entlassung_ts",
            )
        )
    )
    pre_admission_triage_count = sum(
        encounter.triage_time < encounter.admission
        for encounter in encounters
    )

    print(f"Wrote {len(all_rows)} CDA snapshots to {args.output}")
    print(f"Encounters: {len(encounters)}")
    print(
        "Triage: "
        + ", ".join(
            f"{label}={triage_counts[label]}" for label in TRIAGE_ORDER
        )
    )
    print("Hourly arrivals: " + ",".join(str(value) for value in hourly_counts))
    print(
        "Triage one minute before admission: "
        f"{pre_admission_triage_count}"
    )
    print(f"Rows with at least one empty clinical field: {blank_field_rows}")
    print(
        "Synthetic changes: "
        + ", ".join(
            f"{name}={action_counts[name]}" for name in sorted(action_counts)
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
