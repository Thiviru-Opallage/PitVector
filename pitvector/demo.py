"""Deterministic offline scenario. Driver labels are illustrative."""

from .domain import Car, Race

DRIVERS = (
    "NOR",
    "VER",
    "LEC",
    "HAM",
    "PIA",
    "SAI",
    "RUS",
    "ALO",
    "PER",
    "STR",
    "HUL",
    "TSU",
    "ALB",
    "RIC",
    "GAS",
    "OCO",
    "BOT",
    "MAG",
    "ZHO",
    "SAR",
)


def demo(completed: int = 18, driver: str = "NOR", position: int = 3, tyre: str = "MEDIUM") -> Race:
    order = [code for code in DRIVERS if code != driver]
    order.insert(position - 1, driver)
    cars = tuple(
        Car(
            code,
            0.015 if code == driver else idx * 0.097 - 0.15,
            idx * 1.85,
            tyre if code == driver else ("MEDIUM" if idx % 3 else "HARD"),
            completed,
        )
        for idx, code in enumerate(order)
    )
    return Race("Silverstone practice scenario", 52, completed, cars, leader_elapsed=completed * 91)
