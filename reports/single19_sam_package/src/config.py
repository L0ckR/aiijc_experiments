ARTEFACT_COLUMNS = [
    "OUTPUT:abstract", "OUTPUT:artifacts", "OUTPUT:intersection", "OUTPUT:lowpoly",
    "OUTPUT:noisy", "OUTPUT:open", "OUTPUT:partial", "OUTPUT:scale", "OUTPUT:set",
    "OUTPUT:simple",
]
TARGET_COLUMNS = ARTEFACT_COLUMNS + ["OUTPUT:quality"]
SUBMISSION_COLUMNS = [column.removeprefix("OUTPUT:") for column in TARGET_COLUMNS]
IMAGE_SIZE = 224
