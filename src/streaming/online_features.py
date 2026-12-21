"""
The model's 28 features, computed one payment at a time.

The batch code (src/features/build_features.py) sees the whole table at once. A stream
does not, so this module keeps a small memory per account instead. Both must give the
same values: a model trained on one definition and fed another makes wrong predictions
without any error. `python -m src.streaming.check_features` compares the two.

The batch rule is "use only payments with a STRICTLY EARLIER timestamp". Several payments
often share the same minute, so a payment is not added to the memory when it arrives. It
waits in `_pending` until the clock moves on.

Payments must arrive in time order. An older one raises LatePayment.
"""

import math
from datetime import datetime, timezone

DAY, SIX_HOURS = 24 * 3600, 6 * 3600
MICRO = 1_000_000          # money is summed in whole millionths of a dollar (see _Side)


class LatePayment(ValueError):
    """The payment is older than one that was already processed."""


def to_seconds(timestamp):
    """A datetime without a time zone -> whole seconds, the same on every computer."""
    return int(timestamp.replace(tzinfo=timezone.utc).timestamp())


class _Side:
    """
    What one account did in one direction (paid out, or received).

    Holds the last 24 hours of payments with running totals. The totals are integers:
    adding and removing decimals millions of times leaves small errors behind, and
    integers do not.
    """
    __slots__ = ("items", "start24", "start6", "sum24", "new6", "last", "distinct")

    def __init__(self):
        self.items = []        # (time, micro-dollars, first payment of this pair?)
        self.start24 = 0       # items before this index are older than 24 hours
        self.start6 = 0        # ... older than 6 hours
        self.sum24 = 0
        self.new6 = 0
        self.last = None       # time of the most recent payment
        self.distinct = 0      # different counterparties so far

    def expire(self, now):
        """Move the window starts forward. A payment exactly 24 hours old still counts."""
        items, n = self.items, len(self.items)
        i, oldest = self.start24, now - DAY
        while i < n and items[i][0] < oldest:
            self.sum24 -= items[i][1]
            i += 1
        self.start24 = i
        j, oldest = self.start6, now - SIX_HOURS
        while j < n and items[j][0] < oldest:
            self.new6 -= items[j][2]
            j += 1
        self.start6 = j
        if i > 32 and i * 2 > n:                      # free the expired half now and then
            del items[:i]
            self.start24, self.start6 = 0, j - i

    def add(self, when, micro, is_new):
        self.items.append((when, micro, is_new))
        self.sum24 += micro
        self.new6 += is_new
        self.last = when


_EMPTY = _Side()


class OnlineFeatures:
    def __init__(self, usd_per_unit):
        self.usd_per_unit = dict(usd_per_unit)
        self.now = None
        self._ids = {}             # account ID -> small integer (saves a lot of memory)
        self._out, self._in = {}, {}
        self._pairs = set()        # every (sender, receiver) pair seen so far
        self._pending = []         # payments of the current moment, not yet in the memory

    # ---------------------------------------------------------------- time
    def _advance(self, when):
        if self.now is not None and when < self.now:
            raise LatePayment(f"{when} is before {self.now}")
        if when != self.now:
            self._flush()
            self.now = when

    def _flush(self):
        """Add the waiting payments to the memory."""
        if not self._pending:
            return
        now, pairs = self.now, self._pairs
        first_time = set()
        for s, r, micro in self._pending:
            pair = (s << 32) | r
            is_new = pair not in pairs            # all payments in the pair's first moment count
            if is_new:
                first_time.add((s, r))
            out, inn = self._side(self._out, s), self._side(self._in, r)
            out.expire(now)
            inn.expire(now)
            out.add(now, micro, is_new)
            inn.add(now, micro, is_new)
        for s, r in first_time:
            pairs.add((s << 32) | r)
            self._out[s].distinct += 1
            self._in[r].distinct += 1
        self._pending.clear()

    @staticmethod
    def _side(table, key):
        side = table.get(key)
        if side is None:
            side = table[key] = _Side()
        return side

    def _id(self, account):
        return self._ids.setdefault(account, len(self._ids))

    # ---------------------------------------------------------------- use
    def observe(self, when, sender, receiver, amount_usd):
        """Remember a payment without calculating features (used to load past history)."""
        self._advance(when)
        self._pending.append((self._id(sender), self._id(receiver), round(amount_usd * MICRO)))

    def compact(self):
        """
        Forget payments older than 24 hours for every account (saves memory).
        The waiting payments stay in `_pending`: more of the same moment may still come.
        """
        if self.now is None:
            return
        for table in (self._out, self._in):
            for side in table.values():
                side.expire(self.now)
                if side.start24:
                    del side.items[: side.start24]
                    side.start6 -= side.start24
                    side.start24 = 0

    def process(self, txn):
        """Features for one Transaction. It then becomes history for later payments."""
        when = to_seconds(txn.timestamp)
        self._advance(when)
        usd = txn.amount_paid * self.usd_per_unit[txn.payment_currency]
        s, r = self._id(txn.from_account_id), self._id(txn.to_account_id)

        s_out, s_in = self._out.get(s, _EMPTY), self._in.get(s, _EMPTY)
        r_out, r_in = self._out.get(r, _EMPTY), self._in.get(r, _EMPTY)
        for side in (s_out, s_in, r_out, r_in):
            if side is not _EMPTY:
                side.expire(when)

        def minutes_since(last):
            return -1.0 if last is None else (when - last) / 60

        moment: datetime = txn.timestamp
        s_in_log = math.log10(1 + s_in.sum24 / MICRO)
        features = {
            "log_amount_usd": math.log10(usd),
            "is_cross_currency": txn.receiving_currency != txn.payment_currency,
            "is_self_transfer": s == r,
            "is_same_bank": txn.from_bank == txn.to_bank,
            "hour": moment.hour,
            "day_of_week": moment.weekday(),
            "is_weekend": moment.weekday() >= 5,
            "payment_format": txn.payment_format,
            "sender_out_count_24h": len(s_out.items) - s_out.start24,
            "sender_out_log_usd_24h": math.log10(1 + s_out.sum24 / MICRO),
            "sender_minutes_since_prev_out": minutes_since(s_out.last),
            "sender_distinct_receivers_before": s_out.distinct,
            "is_new_counterparty": ((s << 32) | r) not in self._pairs,
            "receiver_in_count_24h": len(r_in.items) - r_in.start24,
            "receiver_in_log_usd_24h": math.log10(1 + r_in.sum24 / MICRO),
            "receiver_minutes_since_prev_in": minutes_since(r_in.last),
            "receiver_distinct_senders_before": r_in.distinct,
            "sender_out_count_6h": len(s_out.items) - s_out.start6,
            "sender_new_receivers_6h": s_out.new6,
            "receiver_in_count_6h": len(r_in.items) - r_in.start6,
            "receiver_new_senders_6h": r_in.new6,
            "sender_in_count_24h": len(s_in.items) - s_in.start24,
            "sender_in_log_usd_24h": s_in_log,
            "sender_minutes_since_last_in": minutes_since(s_in.last),
            "amount_vs_recent_in": math.log10(1 + usd) - s_in_log,
            "receiver_out_count_24h": len(r_out.items) - r_out.start24,
            "receiver_minutes_since_last_out": minutes_since(r_out.last),
            "is_reverse_pair_seen": ((r << 32) | s) in self._pairs,
        }
        self._pending.append((s, r, round(usd * MICRO)))
        return features
