"""KnowFlow Studio M2: Platform-agnostic reference analysis (`knowflow ref`).

MIT repository boundary: defines only neutral local-file import manifests
(`import_manifest.json`) and local/API analysis pipelines. Contains ZERO
platform scraper, cookie extraction, or anti-bot bypass logic.
"""

from backend.ref.manifest import (
    DEFAULT_USER_RIGHTS_NOTICE,
    ImportItemKind,
    ImportItemStatus,
    LocalImportItem,
    LocalImportManifest,
    ManifestScanResult,
    RefManifestError,
    load_import_manifest,
    mark_item_status,
    scan_and_update_manifest,
)

__all__ = [
    "DEFAULT_USER_RIGHTS_NOTICE",
    "ImportItemKind",
    "ImportItemStatus",
    "LocalImportItem",
    "LocalImportManifest",
    "ManifestScanResult",
    "RefManifestError",
    "load_import_manifest",
    "mark_item_status",
    "scan_and_update_manifest",
]
