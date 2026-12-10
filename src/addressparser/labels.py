"""Address component labels and the per-character tag scheme."""

LABELS = (
    "name",          # venue / building / business name
    "house_number",
    "street",
    "unit",          # apartment, suite, floor, etc.
    "district",      # suburb, neighbourhood, borough, city district, township
    "city",
    "region",        # state, province, prefecture, etc.
    "postcode",
    "country",
)
LABEL_ID = {name: i for i, name in enumerate(LABELS)}

# Tag 0 is "outside" (separators, noise). Each label has a Begin and an Inside tag
# so two adjacent spans with the same label stay separable.
O = 0
NUM_TAGS = 1 + 2 * len(LABELS)


def begin_tag(label_id: int) -> int:
    return 1 + 2 * label_id


def inside_tag(label_id: int) -> int:
    return 2 + 2 * label_id


def tag_label(tag: int) -> int | None:
    return None if tag == O else (tag - 1) // 2


def tag_is_begin(tag: int) -> bool:
    return tag != O and (tag - 1) % 2 == 0
