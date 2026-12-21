"""Plain-English names for the model's feature groups."""

# Names for a whole feature group, for charts that count many alerts together
# (describe() words one alert, so its text carries that alert's own numbers).
GROUP_LABELS = {
    "log_amount_usd": "Payment amount",
    "is_new_counterparty": "First payment between two accounts",
    "is_reverse_pair_seen": "Receiver paid this sender before (loop)",
    "sender_minutes_since_prev_out": "Time since the sender's previous payment",
    "receiver_minutes_since_prev_in": "Time since the receiver was last paid",
    "sender_minutes_since_last_in": "Time since the sender last received money",
    "receiver_minutes_since_last_out": "Time since the receiver last paid out",
    "sender_distinct_receivers_before": "Number of accounts the sender has paid",
    "receiver_distinct_senders_before": "Number of accounts that paid the receiver",
    "sender_out_count_6h": "Sender's payments in the last 6 hours",
    "sender_out_count_24h": "Sender's payments in the last 24 hours",
    "amount_vs_recent_in": "Payment compared with money recently received",
}


def group_label(group):
    return GROUP_LABELS.get(group, str(group).replace("_", " ").capitalize())
