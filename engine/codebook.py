"""Codebook: every reason code maps to one node of the metric tree.

Metric: R90 = share of anchor customers who complete another valid booking
within 90 days of the anchor booking.

R90 is decomposed per household need that can arise in the window:
    N  need arises in the 90-day window          (mostly NOT influenceable)
    R  need is recognised and acted on in time   (customer-side, influenceable)
    C  Urban Company comes to mind for that need (customer-side, influenceable)
    S  UC is chosen over the alternative         (partly influenceable)
    F  booking completes validly (no redo/refund/cancel)  (partly influenceable)

"addressable" says whether a product change working only from the customer's
side, with no price, discount, membership or professional-management change,
could move the node for this reason.
"""

METRIC_NODES = {
    "N": "Need arises in window",
    "R": "Need recognised & acted on in time",
    "C": "UC considered for the need",
    "S": "UC chosen over alternative",
    "F": "Booking completes validly",
}

# code -> (label, metric node, addressable from customer side, failure-driven?)
REASON_CODES = {
    "quality_failure": ("Job done badly / incomplete", "F", False, True),
    "reliability_noshow": ("No-show, late, cancelled by professional", "F", False, True),
    "billing_surprise": ("Unexpected charge or scope at the door", "S", True, True),
    "support_access": ("Could not reach a human / slow resolution", "F", False, True),
    "price_value": ("Feels expensive, thinks twice", "S", False, False),
    "scope_gap": ("Did not know what was included / needed", "S", True, False),
    "local_default": ("Local guy, building staff or neighbour is the default", "C", True, False),
    "category_unaware": ("Did not know or think UC does that job", "C", True, False),
    "no_need_yet": ("Nothing needed in the window", "N", False, False),
    "need_unnoticed": ("Need existed but was not noticed / postponed", "R", True, False),
    "planned_cadence": ("Books on a planned schedule", "R", True, False),
    "occasion_driven": ("Books for festivals, guests, moves", "N", False, False),
    "same_pro_attachment": ("Wants the same professional again", "S", False, False),
    "advice_value": ("Valued advice on what the home needs", "R", True, False),
    "verification_gap": ("Could not judge if the job was done right", "F", True, False),
    "coverage_gap": ("Service not available after a move / in area", "S", False, False),
    "diy": ("Does it themselves", "S", True, False),
    "competitor_app": ("Used another app", "S", False, False),
    "prior_good_experience": ("Came back because the last job went well", "S", True, False),
}

STANCES = [
    "rebooked",          # says they booked UC again
    "intends_rebook",    # says they will
    "conditional",       # would rebook only if ...
    "undecided",
    "churn_intent",      # says they will not use UC again
    "switched_local",    # moved to local provider / building staff
    "switched_other",    # moved to another app or DIY
    "na",
]

TRIGGERS = ["planned", "reactive", "occasion", "life_event", "unknown"]

ALTERNATIVES = [
    "none", "local_provider", "building_staff", "neighbour_referral",
    "family_friend", "whatsapp_group", "other_app", "diy", "brand_service", "unknown",
]

CATEGORIES = [
    "ac_appliance", "cleaning", "salon_spa", "plumbing_electrical_carpentry",
    "pest_control", "water_purifier", "painting", "instahelp", "other", "unknown",
]

HOUSEHOLD_CUES = [
    "elderly_parents", "kids", "working_couple", "single_or_flatmates",
    "tenant", "owner", "pets", "unknown",
]

ACQUISITION = ["word_of_mouth", "ad", "search", "instahelp", "native_product", "unknown"]


def reason_table():
    """Rows for display: code, label, node, addressable, failure_driven."""
    return [
        {"code": k, "label": v[0], "node": v[1], "node_label": METRIC_NODES[v[1]],
         "addressable": v[2], "failure_driven": v[3]}
        for k, v in REASON_CODES.items()
    ]


CODING_SCHEMA = {
    "name": "record_coding",
    "description": "Record the structured coding of one customer post about home services.",
    "input_schema": {
        "type": "object",
        "properties": {
            "relevant": {"type": "boolean", "description": "Is this about booking or using a home service in India?"},
            "is_customer_voice": {"type": "boolean", "description": "False for company statements, marketing copy, analyst notes."},
            "category": {"type": "string", "enum": CATEGORIES},
            "city": {"type": "string", "description": "City if stated, else 'unknown'."},
            "sentiment_band": {"type": "string", "enum": ["pos", "neu", "neg"]},
            "stance": {"type": "string", "enum": STANCES},
            "reasons": {"type": "array", "items": {"type": "string", "enum": list(REASON_CODES)}},
            "trigger": {"type": "string", "enum": TRIGGERS},
            "alternative": {"type": "string", "enum": ALTERNATIVES},
            "household": {"type": "array", "items": {"type": "string", "enum": HOUSEHOLD_CUES}},
            "acquisition": {"type": "string", "enum": ACQUISITION},
            "nothing_went_wrong": {"type": "boolean", "description": "True if the post does not describe a failed, poor or disputed job."},
            "evidence": {"type": "string", "description": "The shortest span (max 20 words) that justifies the stance and reasons."},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        },
        "required": ["relevant", "is_customer_voice", "category", "sentiment_band", "stance",
                     "reasons", "trigger", "alternative", "nothing_went_wrong", "confidence"],
    },
}
