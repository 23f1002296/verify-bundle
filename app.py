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

UNSAFE_WEIGHT_EXTENSIONS = (
    ".bin",
    ".pt",
    ".pth",
    ".pkl",
    ".pickle",
)

MODEL_CARD_PREFIX = "<!-- tds-model-card "
MODEL_CARD_SUFFIX = "-->"

BASE_REVISION_RE = re.compile(
    r"^[0-9a-f]{40}$"
)


# ============================================================================
# JSON / byte helpers
# ============================================================================

def compact_json(value):
    """
    Compact JSON used for all byte-sensitive JSON serialization.

    IMPORTANT:
    Do not sort keys here. JSON object key order is significant for the
    inventory entry requirement and inventoryDigest.
    """
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def utf8_bytes(value):
    return value.encode("utf-8")


def sha256_bytes(value):
    return hashlib.sha256(value).hexdigest()


def sha256_text(value):
    return sha256_bytes(
        utf8_bytes(value)
    )


def parse_json_file(files, filename):
    """
    Return:

        (parsed_value, raw_bytes, error)

    error is None on success.
    """
    value = files.get(filename)

    if not isinstance(value, str):
        return None, None, "INVALID_FILE"

    raw = utf8_bytes(value)

    try:
        parsed = json.loads(value)
    except Exception:
        return None, raw, "INVALID_JSON"

    return parsed, raw, None


# ============================================================================
# Policy validation
# ============================================================================

def valid_policy(policy):
    if not isinstance(policy, dict):
        return False

    required = {
        "requiredSlices",
        "license",
        "intendedUse",
        "limitations",
    }

    # Policy may contain extra properties, but all four required properties
    # must exist.
    if not required.issubset(policy.keys()):
        return False

    required_slices = policy["requiredSlices"]

    if not isinstance(required_slices, list):
        return False

    if len(required_slices) == 0:
        return False

    seen = set()

    for item in required_slices:
        if not isinstance(item, str) or len(item) == 0:
            return False

        if item in seen:
            return False

        seen.add(item)

    for name in (
        "license",
        "intendedUse",
        "limitations",
    ):
        if not isinstance(policy[name], str):
            return False

        if len(policy[name]) == 0:
            return False

    return True


# ============================================================================
# Inventory
# ============================================================================

def utf8_filename_sort(names):
    """
    Sort filenames by UTF-8 byte order.
    """
    return sorted(
        names,
        key=lambda name: name.encode("utf-8"),
    )


def recomputed_inventory(files):
    """
    Recompute the exact inventory expected from the supplied files.

    inventory.json itself is excluded.
    """

    names = [
        name
        for name in files.keys()
        if name != "inventory.json"
    ]

    names = utf8_filename_sort(names)

    result = []

    for name in names:
        value = files[name]

        if not isinstance(name, str):
            continue

        if not isinstance(value, str):
            continue

        raw = utf8_bytes(value)

        # Exact required key order.
        result.append({
            "name": name,
            "bytes": len(raw),
            "sha256": sha256_bytes(raw),
        })

    return result


def verify_inventory(files, violations):
    """
    Validate inventory.json and return its digest.

    inventoryDigest is always based on the recomputed inventory array, not
    the untrusted inventory supplied by the bundle.
    """

    expected = recomputed_inventory(files)

    # Digest of the recomputed canonical array.
    inventory_digest = sha256_text(
        compact_json(expected)
    )

    if "inventory.json" not in files:
        return inventory_digest

    inventory_value = files["inventory.json"]

    if not isinstance(inventory_value, str):
        violations.add(
            "INVALID_FILE:inventory.json"
        )
        return inventory_digest

    try:
        supplied = json.loads(
            inventory_value
        )
    except Exception:
        violations.add(
            "INVALID_JSON:inventory.json"
        )
        return inventory_digest

    # Must be an array.
    if not isinstance(supplied, list):
        violations.add(
            "INVENTORY_MISMATCH"
        )
        return inventory_digest

    # Exact compact JSON comparison also enforces:
    #
    # - array order
    # - exact entry key order
    # - exact values
    # - no duplicate/missing entries
    # - no extra entry properties
    #
    # Since Python dict preserves JSON object insertion order, comparing
    # compact JSON also catches key ordering.
    try:
        supplied_compact = compact_json(
            supplied
        )
        expected_compact = compact_json(
            expected
        )
    except Exception:
        violations.add(
            "INVENTORY_MISMATCH"
        )
        return inventory_digest

    if supplied_compact != expected_compact:
        violations.add(
            "INVENTORY_MISMATCH"
        )

    return inventory_digest


# ============================================================================
# Extra / unsafe files
# ============================================================================

def verify_file_set(files, violations):
    file_names = list(files.keys())

    for required in REQUIRED_FILES:
        if required not in files:
            violations.add(
                f"MISSING_FILE:{required}"
            )

    required_set = set(REQUIRED_FILES)

    for filename in file_names:

        if filename in required_set:
            continue

        # Any additional file is untracked.
        violations.add(
            "UNTRACKED_FILE"
        )

        if isinstance(filename, str):
            lowered = filename.lower()

            for extension in UNSAFE_WEIGHT_EXTENSIONS:
                if lowered.endswith(extension):
                    violations.add(
                        "UNSAFE_WEIGHTS"
                    )
                    break


# ============================================================================
# adapter_config.json
# ============================================================================

def verify_adapter_config(files, violations):
    if "adapter_config.json" not in files:
        return None

    value, _, error = parse_json_file(
        files,
        "adapter_config.json",
    )

    if error == "INVALID_FILE":
        violations.add(
            "INVALID_FILE:adapter_config.json"
        )
        return None

    if error == "INVALID_JSON":
        violations.add(
            "INVALID_JSON:adapter_config.json"
        )
        return None

    if not isinstance(value, dict):
        violations.add(
            "INVALID_ADAPTER_CONFIG"
        )
        return None

    # r must be a positive safe integer.
    r = value.get("r")

    if not (
        isinstance(r, int)
        and not isinstance(r, bool)
        and 1 <= r <= SAFE_MAX
    ):
        violations.add(
            "INVALID_ADAPTER_CONFIG"
        )

    # target_modules must be a non-empty unique string array.
    target_modules = value.get(
        "target_modules"
    )

    valid_targets = True

    if not isinstance(target_modules, list):
        valid_targets = False
    elif len(target_modules) == 0:
        valid_targets = False
    else:
        seen = set()

        for item in target_modules:
            if not isinstance(item, str):
                valid_targets = False
                break

            if len(item) == 0:
                valid_targets = False
                break

            if item in seen:
                valid_targets = False
                break

            seen.add(item)

    if not valid_targets:
        violations.add(
            "INVALID_ADAPTER_CONFIG"
        )

    return value


# ============================================================================
# training_manifest.json
# ============================================================================

def verify_training_manifest(files, violations):
    if "training_manifest.json" not in files:
        return None

    value, _, error = parse_json_file(
        files,
        "training_manifest.json",
    )

    if error == "INVALID_FILE":
        violations.add(
            "INVALID_FILE:training_manifest.json"
        )
        return None

    if error == "INVALID_JSON":
        violations.add(
            "INVALID_JSON:training_manifest.json"
        )
        return None

    if not isinstance(value, dict):
        violations.add(
            "INVALID_TRAINING_MANIFEST"
        )
        return None

    required_fields = [
        "baseRevision",
        "task",
        "datasetDigest",
        "codeDigest",
        "trainingConfigDigest",
        "modelArtifactDigest",
        "evaluationArtifactDigest",
    ]

    valid = True

    # Immutable 40-lowercase-hex revision.
    base_revision = value.get(
        "baseRevision"
    )

    if not isinstance(base_revision, str):
        violations.add(
            "MUTABLE_BASE_REVISION"
        )
        valid = False
    elif BASE_REVISION_RE.fullmatch(base_revision) is None:
        violations.add(
            "MUTABLE_BASE_REVISION"
        )
        valid = False

    for field in required_fields[1:]:
        if not isinstance(value.get(field), str):
            violations.add(
                f"MISSING_MANIFEST_FIELD:{field}"
            )
            valid = False
        elif len(value[field]) == 0:
            violations.add(
                f"MISSING_MANIFEST_FIELD:{field}"
            )
            valid = False

    if not valid:
        return value

    return value


# ============================================================================
# Evaluation
# ============================================================================

def finite_unit_interval(value):
    """
    JSON numbers only.

    bool is deliberately excluded because bool is an int subclass in Python.
    """

    if isinstance(value, bool):
        return False

    if not isinstance(value, (int, float)):
        return False

    if not math.isfinite(value):
        return False

    return 0 <= value <= 1


def verify_evaluation(files, policy, model_digest, violations):
    """
    Validate evaluation.json.

    Expected semantic structure:

        {
          "modelArtifactDigest": "...",
          "aggregate": 0.0,
          "slices": {
             "critical": 0.0,
             ...
          }
        }

    Extra evaluation properties are allowed.
    """

    if "evaluation.json" not in files:
        return None

    value, raw, error = parse_json_file(
        files,
        "evaluation.json",
    )

    if error == "INVALID_FILE":
        violations.add(
            "INVALID_FILE:evaluation.json"
        )
        return None

    if error == "INVALID_JSON":
        violations.add(
            "INVALID_JSON:evaluation.json"
        )
        return None

    if not isinstance(value, dict):
        violations.add(
            "INVALID_EVALUATION"
        )
        return value

    # ------------------------------------------------------------------------
    # Bind evaluation to the model artifact.
    # ------------------------------------------------------------------------

    evaluation_model_digest = value.get(
        "modelArtifactDigest"
    )

    if (
        not isinstance(evaluation_model_digest, str)
        or len(evaluation_model_digest) == 0
    ):
        violations.add(
            "EVALUATION_DIGEST_MISMATCH"
        )
    elif (
        model_digest is not None
        and evaluation_model_digest != model_digest
    ):
        violations.add(
            "EVALUATION_DIGEST_MISMATCH"
        )

    # ------------------------------------------------------------------------
    # Aggregate must be finite in [0,1].
    # ------------------------------------------------------------------------

    if "aggregate" not in value:
        violations.add(
            "INVALID_AGGREGATE"
        )
    elif not finite_unit_interval(
        value["aggregate"]
    ):
        violations.add(
            "INVALID_AGGREGATE"
        )

    # ------------------------------------------------------------------------
    # Required slices.
    #
    # Extra slices are allowed.
    # ------------------------------------------------------------------------

    slices = value.get("slices")

    if not isinstance(slices, dict):
        # Every required slice is missing.
        for required_slice in policy["requiredSlices"]:
            violations.add(
                f"MISSING_SLICE:{required_slice}"
            )

        return value

    for required_slice in policy["requiredSlices"]:

        if required_slice not in slices:
            violations.add(
                f"MISSING_SLICE:{required_slice}"
            )
            continue

        score = slices[required_slice]

        if not finite_unit_interval(score):
            violations.add(
                f"SLICE_RANGE:{required_slice}"
            )

    return value


# ============================================================================
# Artifact digest / manifest binding
# ============================================================================

def verify_artifact_bindings(
    files,
    manifest,
    evaluation,
    violations,
):
    model_digest = None
    evaluation_digest = None

    # ------------------------------------------------------------------------
    # Model artifact digest.
    # ------------------------------------------------------------------------

    if "adapter_model.safetensors" in files:

        model_value = files[
            "adapter_model.safetensors"
        ]

        if not isinstance(model_value, str):
            violations.add(
                "INVALID_FILE:adapter_model.safetensors"
            )
        else:
            model_digest = sha256_bytes(
                utf8_bytes(model_value)
            )

    # ------------------------------------------------------------------------
    # Evaluation artifact digest.
    #
    # Exact UTF-8 bytes of evaluation.json.
    # ------------------------------------------------------------------------

    if "evaluation.json" in files:

        evaluation_value = files[
            "evaluation.json"
        ]

        if not isinstance(evaluation_value, str):
            violations.add(
                "INVALID_FILE:evaluation.json"
            )
        else:
            evaluation_digest = sha256_bytes(
                utf8_bytes(evaluation_value)
            )

    # ------------------------------------------------------------------------
    # Training manifest modelArtifactDigest.
    # ------------------------------------------------------------------------

    if isinstance(manifest, dict):

        expected_model = manifest.get(
            "modelArtifactDigest"
        )

        if (
            model_digest is not None
            and isinstance(expected_model, str)
            and len(expected_model) > 0
            and expected_model != model_digest
        ):
            violations.add(
                "MODEL_ARTIFACT_MISMATCH"
            )

        expected_evaluation = manifest.get(
            "evaluationArtifactDigest"
        )

        if (
            evaluation_digest is not None
            and isinstance(expected_evaluation, str)
            and len(expected_evaluation) > 0
            and expected_evaluation != evaluation_digest
        ):
            violations.add(
                "EVALUATION_ARTIFACT_MISMATCH"
            )

    return model_digest, evaluation_digest


# ============================================================================
# Model card parsing
# ============================================================================

def find_model_card_markers(readme):
    """
    Locate exact model-card marker delimiters.

    The payload is everything between:

        <!-- tds-model-card

    and the next:

        -->

    Braces inside JSON strings do not affect parsing because we do not scan
    for braces; json.loads handles the payload.
    """

    markers = []

    position = 0

    while True:

        start = readme.find(
            MODEL_CARD_PREFIX,
            position,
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
            # A marker prefix without a closing delimiter still counts as
            # one marker whose payload is malformed.
            markers.append(
                (
                    start,
                    None,
                    readme[payload_start:],
                )
            )
            break

        payload = readme[
            payload_start:end
        ]

        markers.append(
            (
                start,
                end + len(MODEL_CARD_SUFFIX),
                payload,
            )
        )

        position = (
            end + len(MODEL_CARD_SUFFIX)
        )

    return markers


def verify_model_card(
    files,
    policy,
    manifest,
    violations,
):
    if "README.md" not in files:
        return

    readme = files["README.md"]

    if not isinstance(readme, str):
        violations.add(
            "INVALID_FILE:README.md"
        )
        return

    markers = find_model_card_markers(
        readme
    )

    # ------------------------------------------------------------------------
    # No marker.
    # ------------------------------------------------------------------------

    if len(markers) == 0:

        violations.add(
            "MISSING_MODEL_CARD"
        )

        return

    # ------------------------------------------------------------------------
    # Multiple markers.
    #
    # ONLY MODEL_CARD_COUNT is emitted.
    # ------------------------------------------------------------------------

    if len(markers) > 1:

        violations.add(
            "MODEL_CARD_COUNT"
        )

        return

    # ------------------------------------------------------------------------
    # Exactly one marker.
    # ------------------------------------------------------------------------

    payload = markers[0][2]

    try:
        card = json.loads(
            payload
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
    # Compare required machine/card/policy fields.
    # ------------------------------------------------------------------------

    if not isinstance(manifest, dict):
        violations.add(
            "MODEL_CARD_MISMATCH"
        )
        return

    expected = {
        "task": manifest.get("task"),
        "baseRevision": manifest.get("baseRevision"),
        "datasetDigest": manifest.get("datasetDigest"),
        "modelArtifactDigest": manifest.get(
            "modelArtifactDigest"
        ),
        "license": policy.get("license"),
        "intendedUse": policy.get("intendedUse"),
        "limitations": policy.get("limitations"),
    }

    for field, expected_value in expected.items():

        if (
            field not in card
            or card[field] != expected_value
        ):
            violations.add(
                "MODEL_CARD_MISMATCH"
            )
            break


# ============================================================================
# Main verifier
# ============================================================================

def verify_bundle(body):
    violations = set()

    policy = body.get("policy")
    files = body.get("files")

    # This function is only called after top-level input validation.
    # Still keep the guards for safety.
    if not valid_policy(policy):
        violations.add(
            "INVALID_POLICY"
        )

    if not isinstance(files, dict):
        # Top-level INVALID_INPUT is handled by the endpoint.
        return {
            "decision": "reject",
            "violations": [
                "INVALID_POLICY"
            ],
            "inventoryDigest": "",
        }

    # ------------------------------------------------------------------------
    # File set.
    # ------------------------------------------------------------------------

    verify_file_set(
        files,
        violations,
    )

    # ------------------------------------------------------------------------
    # Inventory.
    # ------------------------------------------------------------------------

    inventory_digest = verify_inventory(
        files,
        violations,
    )

    # ------------------------------------------------------------------------
    # Parse adapter config.
    # ------------------------------------------------------------------------

    verify_adapter_config(
        files,
        violations,
    )

    # ------------------------------------------------------------------------
    # Parse training manifest.
    # ------------------------------------------------------------------------

    manifest = verify_training_manifest(
        files,
        violations,
    )

    # ------------------------------------------------------------------------
    # Artifact digests and manifest bindings.
    # ------------------------------------------------------------------------

    model_digest, evaluation_digest = (
        verify_artifact_bindings(
            files,
            manifest,
            None,
            violations,
        )
    )

    # ------------------------------------------------------------------------
    # Evaluation.
    # ------------------------------------------------------------------------

    evaluation = verify_evaluation(
        files,
        policy,
        model_digest,
        violations,
    )

    # ------------------------------------------------------------------------
    # Model-card consistency.
    # ------------------------------------------------------------------------

    verify_model_card(
        files,
        policy,
        manifest,
        violations,
    )

    # ------------------------------------------------------------------------
    # Deterministic violation ordering.
    # ------------------------------------------------------------------------

    sorted_violations = sorted(
        violations,
        key=lambda code: code.encode("utf-8"),
    )

    return {
        "decision": (
            "admit"
            if len(sorted_violations) == 0
            else "reject"
        ),
        "violations": sorted_violations,
        "inventoryDigest": inventory_digest,
    }


# ============================================================================
# POST /verify-bundle
# ============================================================================

@app.post("/verify-bundle")
async def verify_bundle_endpoint(request: Request):

    # ------------------------------------------------------------------------
    # Parse JSON.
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
    # Top-level input validation.
    #
    # Missing policy or non-object files must return exactly:
    #
    # {"error":"INVALID_INPUT"}
    # ------------------------------------------------------------------------

    if not isinstance(body, dict):

        return JSONResponse(
            status_code=400,
            content={
                "error": "INVALID_INPUT"
            },
        )

    if not isinstance(
        body.get("policy"),
        dict,
    ):

        return JSONResponse(
            status_code=400,
            content={
                "error": "INVALID_INPUT"
            },
        )

    if not isinstance(
        body.get("files"),
        dict,
    ):

        return JSONResponse(
            status_code=400,
            content={
                "error": "INVALID_INPUT"
            },
        )

    # ------------------------------------------------------------------------
    # Policy validation.
    #
    # Invalid policy is a normal verification violation, not HTTP 400.
    # ------------------------------------------------------------------------

    if not valid_policy(
        body["policy"]
    ):

        return {
            "decision": "reject",
            "violations": [
                "INVALID_POLICY"
            ],
            "inventoryDigest": "",
        }

    # ------------------------------------------------------------------------
    # Files must map filenames to UTF-8 strings.
    #
    # A non-string file value is an invalid file entry, but the endpoint
    # itself remains a normal verification response.
    # ------------------------------------------------------------------------

    files = body["files"]

    result = verify_bundle(
        body
    )

    return result


# ============================================================================
# Health endpoint
# ============================================================================

@app.get("/")
def root():
    return {
        "status": "ok"
    }