# Paired backend test artifact

The workflow token cannot read the separate private backend repository. This
wheel is built with the normal backend build configuration from the immutable
canonical main commit in `backend-wheel.json`. Every packaged Python source was
compared byte-for-byte with that commit. CI verifies the wheel digest before
installing it. It is a test distribution, not a backend implementation fork or
a release/publication substitute. Update it only after the canonical backend
changes, retaining the source/commit proof. Application runtime alignment uses
the canonical backend checkout and its own source preflight. No native engine
or scientific outputs are included in this artifact.
