# Repository governance and public-release settings

The active CODEOWNERS, contribution and security policy identify the
independent fork maintainer. Original upstream policies are preserved in
upstream commit 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca; do not treat upstream maintainers as fork
reviewers or security contacts. The inherited upstream funding configuration
is retained as historical reference only; R2O does not solicit funding on
behalf of upstream.

Before publication, the repository owner must inspect actual collaborators,
outside collaborators and deploy keys; verify that only intended identities
have write/admin access; enable private vulnerability reporting; and review
external fork approval, read-only tokens and secret restrictions. Protect
main and release tags from unauthorized force pushes or deletion, require
the CPU check for ordinary changes and preserve an explicitly authorized
owner direct-commit path. CODEOWNERS is review routing, not access control.
The connector cannot make or independently verify these administrative
settings. Do not reduce protections to enable CI.
