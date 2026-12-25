"""Explicit merge map and support-team routing table for negative reasons.

Rare-class merge justification (from data/processed/train.csv, 6,355 negative rows):
- "Damaged Luggage" (56 rows, 0.9%) + "Lost Luggage" (523 rows, 8.2%)
  -> "Baggage Issues" (579 rows, 9.1%): both belong to the baggage desk.
- "longlines" (115 rows, 1.8%) + "Customer Service Issue" (2,034 rows, 32.0%)
  -> "Customer Service & Lines" (2,149 rows, 33.8%): queue/wait complaints
  have too few training examples alone and route to frontline support.
"""

from __future__ import annotations

REASON_MERGE_MAP: dict[str, str] = {
    "Customer Service Issue": "Customer Service & Lines",
    "longlines": "Customer Service & Lines",
    "Lost Luggage": "Baggage Issues",
    "Damaged Luggage": "Baggage Issues",
    "Late Flight": "Late Flight",
    "Cancelled Flight": "Cancelled Flight",
    "Flight Booking Problems": "Flight Booking Problems",
    "Bad Flight": "Bad Flight",
    "Flight Attendant Complaints": "Flight Attendant Complaints",
    "Can't Tell": "Unspecified / Can't Tell",
}

TEAM_ROUTING_MAP: dict[str, str] = {
    "Customer Service & Lines": "Customer Support",
    "Late Flight": "Flight Operations",
    "Cancelled Flight": "Rebooking & Disruptions",
    "Baggage Issues": "Baggage Claims",
    "Flight Booking Problems": "Reservations & Billing",
    "Bad Flight": "In-Flight Quality",
    "Flight Attendant Complaints": "Cabin Crew Relations",
    "Unspecified / Can't Tell": "General Triage",
}


def map_reason(raw_reason: str) -> str:
    """Map a raw dataset negativereason label to its merged triage category."""
    return REASON_MERGE_MAP.get(str(raw_reason), "Unspecified / Can't Tell")


def get_owner_team(reason: str) -> str:
    """Return the support team responsible for a merged complaint reason."""
    return TEAM_ROUTING_MAP.get(str(reason), "General Triage")
