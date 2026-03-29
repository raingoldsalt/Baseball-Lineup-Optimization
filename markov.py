from __future__ import annotations
from typing import Dict, Optional, Tuple
import numpy as np

BO_STATES = ["000", "100", "010", "001", "110", "101", "011", "111"]
BO_TO_NUM: Dict[str, int] = {s: int(s, 2) for s in BO_STATES}
NUM_TO_BO: Dict[int, str] = {int(s, 2): s for s in BO_STATES}


def bo_to_ctx4(bo: str) -> str:

    if bo not in BO_TO_NUM:
        raise ValueError(f"base occupancy must be one of {BO_STATES}. got {bo}")
    if bo == "000":
        return "BE"
    if bo == "100":
        return "RO1"
    if bo == "111":
        return "BL"
    return "RISPx"


def _popcount3(num: int) -> int:
    return ((num >> 0) & 1) + ((num >> 1) & 1) + ((num >> 2) & 1)


def apply_event(
    outs: int,
    bo: str,
    event: str,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[int, str, int]:
    if outs not in (0, 1, 2):
        raise ValueError("apply_event expects outs in {0,1,2}")
    if bo not in BO_TO_NUM:
        raise ValueError(f"base occupancy must be one of {BO_STATES}. got {bo}")

    num = BO_TO_NUM[bo]
    b1 = bool(num & 1)
    b2 = bool(num & 2)
    b3 = bool(num & 4)

    # normalize labels
    if event in ("uBB", "IBB", "HBP"):
        event = "BB"
    if event == "SO":
        event = "OUT"

    # --------------------------------------------------------
    # GDP
    # --------------------------------------------------------
    if event == "GDP":
        if bo == "000" or outs == 2:
            next_outs = outs + 1
            if next_outs >= 3:
                return 3, "END", 0
            return next_outs, bo, 0

        next_outs = outs + 2
        if next_outs >= 3:
            return 3, "END", 0

        occupied_bits = [bit for bit in (1, 2, 4) if (num & bit)]
        if not occupied_bits:
            return next_outs, bo, 0

        if rng is None:
            bit_remove = occupied_bits[0]
        else:
            bit_remove = int(rng.choice(occupied_bits))

        new_num = num & (~bit_remove)
        return next_outs, NUM_TO_BO[new_num], 0

    # --------------------------------------------------------
    # OUT
    # --------------------------------------------------------
    if event == "OUT":
        next_outs = outs + 1
        if next_outs >= 3:
            return 3, "END", 0
        return next_outs, bo, 0

    # --------------------------------------------------------
    # SF / SH
    # --------------------------------------------------------
    if event in ("SF", "SH"):
        next_outs = outs + 1
        if next_outs >= 3:
            return 3, "END", 0

        runs = 1 if b3 else 0
        new_b3 = b2
        new_b2 = b1
        new_b1 = False

        new_num = (4 if new_b3 else 0) | (2 if new_b2 else 0) | (1 if new_b1 else 0)
        return next_outs, NUM_TO_BO[new_num], runs

    # --------------------------------------------------------
    # BB / HBP / IBB / uBB
    # --------------------------------------------------------
    if event == "BB":
        runs = 0

        if b1:
            if b2:
                if b3:
                    runs = 1
                    new_num = 7  # stays loaded
                else:
                    new_num = 7  # 1st+2nd -> loaded
            else:
                new_num = 1 | 2 | (4 if b3 else 0)
        else:
            new_num = num | 1

        return outs, NUM_TO_BO[new_num], runs

    # --------------------------------------------------------
    # Hits
    # --------------------------------------------------------
    if event == "1B":
        runs = 1 if b3 else 0
        new_b3 = b2
        new_b2 = b1
        new_b1 = True

        new_num = (4 if new_b3 else 0) | (2 if new_b2 else 0) | 1
        return outs, NUM_TO_BO[new_num], runs

    if event == "2B":
        runs = (1 if b3 else 0) + (1 if b2 else 0)
        new_b3 = b1
        new_num = (4 if new_b3 else 0) | 2 
        return outs, NUM_TO_BO[new_num], runs

    if event == "3B":
        runs = _popcount3(num)
        return outs, "001", runs  

    if event == "HR":
        runs = _popcount3(num) + 1
        return outs, "000", runs

    raise ValueError(f"Unknown event: {event}")


__all__ = [
    "BO_STATES",
    "BO_TO_NUM",
    "NUM_TO_BO",
    "bo_to_ctx4",
    "apply_event",
]