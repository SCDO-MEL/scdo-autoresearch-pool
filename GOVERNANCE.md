# Governance

`scdo-autoresearch-pool` is an MIT-licensed research MVP maintained by Ying Zhang ([SCDO-MEL](https://github.com/SCDO-MEL)). There is currently one maintainer and no separate steering committee, security committee, or foundation.

## Roles

| Role | Who | Authority |
|---|---|---|
| Maintainer | Ying Zhang (SCDO-MEL) | Merge rights, release decisions, security response, repository settings |
| Contributor | Anyone who opens an issue or pull request | Propose changes; no merge rights by default |
| Operator | Anyone who runs a coordinator or worker | Responsible for tokens, sandbox flags, and host security on their machines |

## Decision making

- Day-to-day changes are proposed as pull requests against `main`.
- The maintainer reviews for correctness, tests, security impact, and fit with the architecture.
- Security-sensitive changes (coordinator auth, worker isolation, contract settlement, CI permissions) need an explicit review note in the pull request.
- If the project gains additional maintainers, this file will be updated with their GitHub handles and the merge policy. Until then, do not assume a vote or committee exists.

## Security

The maintainer is the security contact. Report vulnerabilities privately as described in `SECURITY.md`. Confirmed issues are fixed on `main` and disclosed through GitHub Security Advisories when appropriate.

## Changes to this document

Governance changes are made by pull request and take effect when merged to `main`.
