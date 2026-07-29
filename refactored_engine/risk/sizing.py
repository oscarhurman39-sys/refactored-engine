from decimal import Decimal, ROUND_DOWN

from refactored_engine.domain.models import InstrumentSpec


def size_for_cash_risk(cash_risk: Decimal, entry: Decimal, stop: Decimal,
                       instrument: InstrumentSpec) -> tuple[Decimal, Decimal]:
    distance = abs(entry - stop)
    ticks = distance / instrument.tick_size
    cash_per_lot = ticks * instrument.tick_value
    if cash_per_lot <= 0:
        return Decimal("0"), Decimal("0")
    raw = cash_risk / cash_per_lot
    steps = (raw / instrument.quantity_step).to_integral_value(rounding=ROUND_DOWN)
    quantity = steps * instrument.quantity_step
    quantity = min(quantity, instrument.quantity_maximum)
    if quantity < instrument.quantity_minimum:
        return Decimal("0"), Decimal("0")
    return quantity, quantity * cash_per_lot
