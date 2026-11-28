#!/usr/bin/env bash
# Onboard the two demo tenants and ingest their corpora with per-document ACLs.
# Idempotent: re-running is safe.
set -euo pipefail

ragctl tenant create acme   --name "Acme Robotics"     2>/dev/null || true
ragctl tenant create globex --name "Globex Industrial" 2>/dev/null || true

ragctl ingest data/acme/hr-handbook.md       --tenant acme   --acl reader
ragctl ingest data/acme/security-standard.md --tenant acme   --acl reader
ragctl ingest data/acme/compensation.md      --tenant acme   --acl hr    --classification restricted
ragctl ingest data/acme/vendor-msa.md        --tenant acme   --acl legal --classification confidential
ragctl ingest data/globex/hr-handbook.md     --tenant globex --acl reader
ragctl ingest data/globex/compensation.md    --tenant globex --acl hr    --classification restricted

echo
ragctl stats
