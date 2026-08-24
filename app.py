import hashlib
import json
import math
import re

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse


app = FastAPI()

SAFE_MAX = 9007199254740991

REQUIRED_FILES = [
    "README.md",
    "training_manifest.json",
    "evaluation.json",
    "inventory.json",
    "adapter_model.safetensors",
    "adapter_config.json",
]

UNSAFE_EXTENSIONS = (
    ".bin",
    ".pt",
    ".pth",
    ".pkl",
    ".pickle",
)

BASE_REVISION_RE = re.compile(r"^[0-9a-f]{40}$")

MODEL_CARD_PREFIX = "<!-- tds-model-card "
MODEL_CARD_SUFFIX = "-->"


# ============================================================================
# Canonical JSON
# ============================================================================

def compact_json(value):
    """
    Compact JSON.

    Do NOT sort object keys here.

    Inventory object key order is explicitly significant:
        name, bytes, sha256

    JSON arrays preserve their supplied order.
    """
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def utf8(value):
    return value.encode("utf-8")


def sha256(value):
    return hashlib.sha256(value).hexdigest()


def sha256_text(value):
    return sha256(utf8(value))


# ============================================================================
# Primitive validation
# ============================================================================

def nonempty_string(value):
    return isinstance(value, str) and len(value) > 0


def safe_positive_int(value):
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and 1 <= value <= SAFE_MAX
    )


# ============================================================================
# Top-level validation
# ============================================================================

def valid_policy(policy):
    if not isinstance(policy, dict):
        return False

    if not isinstance(policy.get("requiredSlices"), list):
        return False

    slices = policy["requiredSlices"]

    if len(slices) == 0:
        return False

    seen = set()

    for item in slices:
        if not nonempty_string(item):
            return False

        if item in seen:
            return False

        seen.add(item)

    for field in (
        "license",
        "intendedUse",
        "limitations",
    ):
        if not nonempty_string(policy.get(field)):
            return False

    return True


def valid_files_container(files):
    return isinstance(files, dict)


# ============================================================================
# File inventory
# ============================================================================

def filename_sort_key(name):
    """
    UTF-8 byte ordering.
    """
    return name.encode("utf-8")


def expected_inventory(files):
    """
    Recompute inventory from the supplied files.

    inventory.json itself is excluded.
    Every other supplied file is included.
    """

    names = [
        name
        for name in files.keys()
        if name != "inventory.json"
    ]

    names.sort(key=filename_sort_key)

    entries = []

    for name in names:

        value = files[name]

        # Top-level JSON object keys are strings. Keep this defensive guard.
        if not isinstance(name, str):
            continue

        if not isinstance(value, str):
            # The request contract says files are UTF-8 strings.
            # Do not manufacture a byte representation for non-strings.
            continue

        raw = utf8(value)

        # Exact insertion order:
        # name, bytes, sha256
        entries.append({
            "name": name,
            "bytes": len(raw),
            "sha256": sha256(raw),
        })

    return entries


def inventory_digest(entries):
    """
    SHA-256 of the exact compact JSON representation of the recomputed
    inventory array.
    """
    return sha256_text(
        compact_json(entries)
    )


def verify_required_files(files, violations):
    for name in REQUIRED_FILES:
        if name not in files:
            violations.add(
                f"MISSING_FILE:{name}"
            )


def verify_file_values(files, violations):
    """
    Every supplied file must be a UTF-8 string.
    """

    for name, value in files.items():

        if not isinstance(name, str):
            violations.add(
                "UNTRACKED_FILE"
            )
            continue

        if not isinstance(value, str):
            violations.add(
                f"INVALID_FILE:{name}"
            )


def verify_extra_files(files, violations):
    required = set(REQUIRED_FILES)

    for name in files.keys():

        if name in required:
            continue

        violations.add(
            "UNTRACKED_FILE"
        )

        if isinstance(name, str):
            lowered = name.lower()

            if any(
                lowered.endswith(ext)
                for ext in UNSAFE_EXTENSIONS
            ):
                violations.add(
                    "UNSAFE_WEIGHTS"
                )


def verify_inventory(files, violations):
    """
    Validate inventory.json against the exact recomputed inventory.
    """

    expected = expected_inventory(files)

    digest = inventory_digest(expected)

    if "inventory.json" not in files:
        return digest

    supplied_text = files["inventory.json"]

    if not isinstance(supplied_text, str):
        violations.add(
            "INVALID_FILE:inventory.json"
        )
        return digest

    try:
        supplied = json.loads(
            supplied_text
        )
    except Exception:
        violations.add(
            "INVALID_JSON:inventory.json"
        )
        return digest

    if not isinstance(supplied, list):
        violations.add(
            "INVENTORY_MISMATCH"
        )
        return digest

    # Exact compact comparison:
    #
    # - exact array order
    # - exact entry count
    # - exact filenames
    # - exact byte counts
    # - exact hashes
    # - exact entry key order
    # - no extra properties
    #
    # Because Python preserves JSON object insertion order, compact_json()
    # retains the key order found in the submitted JSON.
    try:
        actual_compact = compact_json(
            supplied
        )

        expected_compact = compact_json(
            expected
        )
    except Exception:
        violations.add(
            "INVENTORY_MISMATCH"
        )
        return digest

    if actual_compact != expected_compact:
        violations.add(
            "INVENTORY_MISMATCH"
        )

    return digest


# ============================================================================
# JSON file parser
# ============================================================================

def read_json_file(files, name, violations):
    if name not in files:
        return None

    text = files[name]

    if not isinstance(text, str):
        violations.add(
            f"INVALID_FILE:{name}"
        )
        return None

    try:
        return json.loads(text)
    except Exception:
        violations.add(
            f"INVALID_JSON:{name}"
        )
        return None


# ============================================================================
# Adapter configuration
# ============================================================================

def verify_adapter_config(files, violations):
    config = read_json_file(
        files,
        "adapter_config.json",
        violations,
    )

    if config is None:
        return None

    if not isinstance(config, dict):
        violations.add(
            "INVALID_ADAPTER_CONFIG"
        )
        return None

    r = config.get("r")

    if not safe_positive_int(r):
        violations.add(
            "INVALID_ADAPTER_CONFIG"
        )

    target_modules = config.get(
        "target_modules"
    )

    valid_targets = True

    if not isinstance(target_modules, list):
        valid_targets = False
    elif len(target_modules) == 0:
        valid_targets = False
    else:
        seen = set()

        for target in target_modules:

            if not nonempty_string(target):
                valid_targets = False
                break

            if target in seen:
                valid_targets = False
                break

            seen.add(target)

    if not valid_targets:
        violations.add(
            "INVALID_ADAPTER_CONFIG"
        )

    return config


# ============================================================================
# Training manifest
# ============================================================================

def verify_training_manifest(files, violations):
    manifest = read_json_file(
        files,
        "training_manifest.json",
        violations,
    )

    if manifest is None:
        return None

    if not isinstance(manifest, dict):
        violations.add(
            "INVALID_TRAINING_MANIFEST"
        )
        return None

    base_revision = manifest.get(
        "baseRevision"
    )

    if (
        not isinstance(base_revision, str)
        or BASE_REVISION_RE.fullmatch(base_revision)
        is None
    ):
        violations.add(
            "MUTABLE_BASE_REVISION"
        )

    required_fields = [
        "task",
        "datasetDigest",
        "codeDigest",
        "trainingConfigDigest",
        "modelArtifactDigest",
        "evaluationArtifactDigest",
    ]

    for field in required_fields:

        value = manifest.get(field)

        if not nonempty_string(value):
            violations.add(
                f"MISSING_MANIFEST_FIELD:{field}"
            )

    return manifest


# ============================================================================
# Artifact hashes
# ============================================================================

def model_artifact_digest(files, violations):
    if "adapter_model.safetensors" not in files:
        return None

    value = files[
        "adapter_model.safetensors"
    ]

    if not isinstance(value, str):
        violations.add(
            "INVALID_FILE:adapter_model.safetensors"
        )
        return None

    return sha256(
        utf8(value)
    )


def evaluation_artifact_digest(files, violations):
    if "evaluation.json" not in files:
        return None

    value = files[
        "evaluation.json"
    ]

    if not isinstance(value, str):
        violations.add(
            "INVALID_FILE:evaluation.json"
        )
        return None

    # IMPORTANT:
    # Hash the exact UTF-8 bytes of evaluation.json.
    # Do not parse and reserialize it first.
    return sha256(
        utf8(value)
    )


# ============================================================================
# Lineage / artifact binding
# ============================================================================

def verify_manifest_artifacts(
    manifest,
    actual_model_digest,
    actual_evaluation_digest,
    violations,
):
    if not isinstance(manifest, dict):
        return

    expected_model = manifest.get(
        "modelArtifactDigest"
    )

    if (
        actual_model_digest is not None
        and isinstance(expected_model, str)
        and expected_model != actual_model_digest
    ):
        violations.add(
            "MODEL_ARTIFACT_MISMATCH"
        )

    expected_evaluation = manifest.get(
        "evaluationArtifactDigest"
    )

    if (
        actual_evaluation_digest is not None
        and isinstance(expected_evaluation, str)
        and expected_evaluation != actual_evaluation_digest
    ):
        violations.add(
            "EVALUATION_ARTIFACT_MISMATCH"
        )


# ============================================================================
# Evaluation
# ============================================================================

def valid_score(value):
    if isinstance(value, bool):
        return False

    if not isinstance(value, (int, float)):
        return False

    return (
        math.isfinite(value)
        and 0 <= value <= 1
    )


def verify_evaluation(
    files,
    policy,
    model_digest,
    violations,
):
    evaluation = read_json_file(
        files,
        "evaluation.json",
        violations,
    )

    if evaluation is None:
        return None

    if not isinstance(evaluation, dict):
        violations.add(
            "INVALID_EVALUATION"
        )
        return None

    # ------------------------------------------------------------------------
    # Evaluation must bind to the actual model artifact.
    # ------------------------------------------------------------------------

    evaluation_model = evaluation.get(
        "modelArtifactDigest"
    )

    if (
        not isinstance(evaluation_model, str)
        or len(evaluation_model) == 0
    ):
        violations.add(
            "EVALUATION_DIGEST_MISMATCH"
        )
    elif (
        model_digest is not None
        and evaluation_model != model_digest
    ):
        violations.add(
            "EVALUATION_DIGEST_MISMATCH"
        )

    # ------------------------------------------------------------------------
    # Aggregate.
    # ------------------------------------------------------------------------

    if "aggregate" not in evaluation:
        violations.add(
            "INVALID_AGGREGATE"
        )
    elif not valid_score(
        evaluation["aggregate"]
    ):
        violations.add(
            "INVALID_AGGREGATE"
        )

    # ------------------------------------------------------------------------
    # Required slices.
    #
    # The evaluation object may contain additional properties and slices.
    # ------------------------------------------------------------------------

    slices = evaluation.get(
        "slices"
    )

    if not isinstance(slices, dict):

        for name in policy["requiredSlices"]:
            violations.add(
                f"MISSING_SLICE:{name}"
            )

        return evaluation

    for name in policy["requiredSlices"]:

        if name not in slices:
            violations.add(
                f"MISSING_SLICE:{name}"
            )
            continue

        if not valid_score(
            slices[name]
        ):
            violations.add(
                f"SLICE_RANGE:{name}"
            )

    return evaluation


# ============================================================================
# Model card
# ============================================================================

def find_markers(readme):
    """
    Find complete marker regions using the literal delimiters.

    We intentionally do not attempt to parse braces ourselves.
    """

    result = []

    cursor = 0

    while True:

        start = readme.find(
            MODEL_CARD_PREFIX,
            cursor,
        )

        if start == -1:
            break

        payload_start = (
            start + len(MODEL_CARD_PREFIX)
        )

        end = readme.find(
            MODEL_CARD_SUFFIX,
            payload_start,
        )

        if end == -1:

            result.append({
                "payload": readme[
                    payload_start:
                ],
                "closed": False,
            })

            break

        result.append({
            "payload": readme[
                payload_start:end
            ],
            "closed": True,
        })

        cursor = (
            end + len(MODEL_CARD_SUFFIX)
        )

    return result


def verify_model_card(
    files,
    policy,
    manifest,
    violations,
):
    if "README.md" not in files:
        return

    readme = files[
        "README.md"
    ]

    if not isinstance(readme, str):
        violations.add(
            "INVALID_FILE:README.md"
        )
        return

    markers = find_markers(
        readme
    )

    # No marker.
    if len(markers) == 0:
        violations.add(
            "MISSING_MODEL_CARD"
        )
        return

    # Multiple markers:
    # emit ONLY MODEL_CARD_COUNT.
    if len(markers) > 1:
        violations.add(
            "MODEL_CARD_COUNT"
        )
        return

    marker = markers[0]

    # Unterminated marker cannot be valid JSON marker.
    if not marker["closed"]:
        violations.add(
            "INVALID_MODEL_CARD"
        )
        return

    try:
        card = json.loads(
            marker["payload"]
        )
    except Exception:
        violations.add(
            "INVALID_MODEL_CARD"
        )
        return

    if not isinstance(card, dict):
        violations.add(
            "INVALID_MODEL_CARD"
        )
        return

    # ------------------------------------------------------------------------
    # Required card fields must match manifest/policy.
    # ------------------------------------------------------------------------

    if not isinstance(manifest, dict):
        violations.add(
            "MODEL_CARD_MISMATCH"
        )
        return

    expected = {
        "task": manifest.get("task"),
        "baseRevision": manifest.get(
            "baseRevision"
        ),
        "datasetDigest": manifest.get(
            "datasetDigest"
        ),
        "modelArtifactDigest": manifest.get(
            "modelArtifactDigest"
        ),
        "license": policy.get(
            "license"
        ),
        "intendedUse": policy.get(
            "intendedUse"
        ),
        "limitations": policy.get(
            "limitations"
        ),
    }

    for field, expected_value in expected.items():

        if (
            field not in card
            or card[field] != expected_value
        ):
            violations.add(
                "MODEL_CARD_MISMATCH"
            )
            return


# ============================================================================
# Complete verification
# ============================================================================

def verify(body):
    policy = body["policy"]
    files = body["files"]

    violations = set()

    # ------------------------------------------------------------------------
    # Policy.
    # ------------------------------------------------------------------------

    if not valid_policy(policy):
        violations.add(
            "INVALID_POLICY"
        )

    # ------------------------------------------------------------------------
    # Required files.
    # ------------------------------------------------------------------------

    verify_required_files(
        files,
        violations,
    )

    # ------------------------------------------------------------------------
    # Every supplied file must be a UTF-8 string.
    # ------------------------------------------------------------------------

    verify_file_values(
        files,
        violations,
    )

    # ------------------------------------------------------------------------
    # Extras and unsafe weight extensions.
    # ------------------------------------------------------------------------

    verify_extra_files(
        files,
        violations,
    )

    # ------------------------------------------------------------------------
    # Inventory.
    #
    # Do this independently even when other files are invalid.
    # ------------------------------------------------------------------------

    digest = verify_inventory(
        files,
        violations,
    )

    # ------------------------------------------------------------------------
    # Adapter config.
    # ------------------------------------------------------------------------

    verify_adapter_config(
        files,
        violations,
    )

    # ------------------------------------------------------------------------
    # Training manifest.
    # ------------------------------------------------------------------------

    manifest = verify_training_manifest(
        files,
        violations,
    )

    # ------------------------------------------------------------------------
    # Exact artifact bytes.
    # ------------------------------------------------------------------------

    actual_model_digest = model_artifact_digest(
        files,
        violations,
    )

    actual_evaluation_digest = (
        evaluation_artifact_digest(
            files,
            violations,
        )
    )

    # ------------------------------------------------------------------------
    # Manifest artifact binding.
    # ------------------------------------------------------------------------

    verify_manifest_artifacts(
        manifest,
        actual_model_digest,
        actual_evaluation_digest,
        violations,
    )

    # ------------------------------------------------------------------------
    # Evaluation binding and scores.
    # ------------------------------------------------------------------------

    verify_evaluation(
        files,
        policy,
        actual_model_digest,
        violations,
    )

    # ------------------------------------------------------------------------
    # Model card.
    # ------------------------------------------------------------------------

    verify_model_card(
        files,
        policy,
        manifest,
        violations,
    )

    # ------------------------------------------------------------------------
    # Deterministic UTF-8 violation ordering.
    # ------------------------------------------------------------------------

    ordered = sorted(
        violations,
        key=lambda x: x.encode("utf-8"),
    )

    return {
        "decision": (
            "admit"
            if len(ordered) == 0
            else "reject"
        ),
        "violations": ordered,
        "inventoryDigest": digest,
    }


# ============================================================================
# POST /verify-bundle
# ============================================================================

@app.post("/verify-bundle")
async def verify_bundle(request: Request):

    # ------------------------------------------------------------------------
    # JSON parsing.
    # ------------------------------------------------------------------------

    try:
        body = await request.json()
    except Exception:
        return JSONResponse(
            status_code=400,
            content={
                "error": "INVALID_INPUT"
            },
        )

    # ------------------------------------------------------------------------
    # Top-level request.
    #
    # Specifically required:
    # missing policy or non-object files => HTTP 400 exactly:
    # {"error":"INVALID_INPUT"}
    # ------------------------------------------------------------------------

    if not isinstance(body, dict):
        return JSONResponse(
            status_code=400,
            content={
                "error": "INVALID_INPUT"
            },
        )

    if "policy" not in body:
        return JSONResponse(
            status_code=400,
            content={
                "error": "INVALID_INPUT"
            },
        )

    if not isinstance(
        body["policy"],
        dict,
    ):
        return JSONResponse(
            status_code=400,
            content={
                "error": "INVALID_INPUT"
            },
        )

    if "files" not in body:
        return JSONResponse(
            status_code=400,
            content={
                "error": "INVALID_INPUT"
            },
        )

    if not isinstance(
        body["files"],
        dict,
    ):
        return JSONResponse(
            status_code=400,
            content={
                "error": "INVALID_INPUT"
            },
        )

    # ------------------------------------------------------------------------
    # Normal verification response.
    # ------------------------------------------------------------------------

    return verify(body)


# ============================================================================
# Health
# ============================================================================

@app.get("/")
def root():
    return {
        "status": "ok"
    }