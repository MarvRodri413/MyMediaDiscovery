# Code Review and Test Checklist

Use this checklist to review the new work on `zoey/evaluation-design` against
`docs/evaluation-design.md`. All items are initially unchecked; this document
does not imply that the implementation has been reviewed or tested.

## 1. Design and scope

- [ ] Read the design handoff and identify the implemented milestone and changes.
- [ ] Check that the implementation matches the agreed contracts and scope.
- [ ] Preserve unrelated work; report issues before making fixes.

## 2. Unused variables and dead code

- [ ] Check for unused local variables, parameters, imports, and assignments.
- [ ] Check for unreachable branches, abandoned helpers, and unused functions.
- [ ] Distinguish intentionally exposed interfaces from genuinely unused code.

## 3. Request failures and error reporting

- [ ] Handle connection failures, timeouts, rate limits, and upstream HTTP errors.
- [ ] Handle malformed JSON, unexpected response shapes, and missing fields.
- [ ] Keep retries bounded and avoid retrying permanent input/authentication errors.
- [ ] Handle expected failures at the application boundary without an unhandled crash.
- [ ] Return actionable messages, consistent error formats, and suitable exit codes.
- [ ] Distinguish successful empty results from service or storage failures.
- [ ] Do not silently swallow errors or disguise programming defects as normal results.

## 4. Input verification

- [ ] Validate types, required fields, nullability, and unknown arguments.
- [ ] Validate numeric ranges, positive IDs, page limits, and slider bounds.
- [ ] Reject booleans where an integer is required; check fractions where relevant.
- [ ] Check empty/whitespace-only strings, date formats, and contradictory constraints.
- [ ] Validate supported options and duplicate values in input collections.
- [ ] Apply consistent validation across Python functions, native tools, and CLI inputs.
- [ ] Reject invalid inputs before network access or persistent writes where practical.

## 5. Test coverage and scenario quality

- [ ] Run the existing suite and tests for the newly added behavior.
- [ ] Measure line and branch coverage where tooling is available; report limitations.
- [ ] Cover successful operations, boundary values, invalid types, and missing values.
- [ ] Cover network failures, malformed responses, and exhausted retry paths.
- [ ] Cover unknown, known-empty, and populated metadata separately.
- [ ] Cover database initialization, migrations, persistence, and rollback failures.
- [ ] Cover malformed settings files, saving, clearing, resetting, and cancelling.
- [ ] Check cross-interface consistency and meaningful end-to-end handoffs.
- [ ] Use isolated fixtures, temporary storage, and mocked external services.
- [ ] Check that tests do not depend on execution order or modify real user data.
- [ ] Assess behavioral assertions and missing scenarios, not only coverage percentage.

## 6. Concurrency and deadlocks

- [ ] Identify actual concurrent operations before assessing synchronization needs.
- [ ] Check shared mutable state, lost updates, and simultaneous settings writes.
- [ ] Check SQLite lock contention, transaction duration, and concurrent writers.
- [ ] Ensure network/model requests do not unnecessarily hold database transactions.
- [ ] Check lock acquisition order, nested locking, and release on exception paths.
- [ ] Ensure contention, waits, and retries have bounded failure behavior.
- [ ] Avoid adding threads, locks, or concurrency abstractions without a demonstrated need.

## 7. Backward compatibility

- [ ] Existing public functions, native tools, CLI commands, and result shapes still work.
- [ ] Existing SQLite databases migrate safely without requiring deletion or data loss.
- [ ] Added model fields round-trip through storage, serialization, and tool schemas.
- [ ] Defaults preserve existing callers and documented behavior.

## 8. Data correctness and persistence

- [ ] Related database changes are atomic and roll back on failure.
- [ ] Partial metadata updates preserve previously known fields when appropriate.
- [ ] Unknown values remain distinct from known-empty collections and valid zero values.
- [ ] IDs, relationships, timestamps, and metadata sources remain consistent.
- [ ] Pagination and ordering do not omit or repeat eligible results unexpectedly.
- [ ] Settings writes are atomic; failed writes preserve the previous valid file.

## 9. Preference semantics

- [ ] First launch and reset produce No preference for every configurable metric.
- [ ] Unset values remain distinct from active 1-10 slider values.
- [ ] Saved preferences remain separate from current-request hard constraints.
- [ ] Current explicit requirements take precedence over saved preferences.
- [ ] Low genre/theme affinity downranks rather than silently excludes movies.
- [ ] Cancel does not save edits; ordinary requests do not rewrite saved settings.
- [ ] Unimplemented scoring features are not presented as already affecting results.

## 10. Resource cleanup and bounded execution

- [ ] HTTP sessions, files, cursors, and database connections close on every path.
- [ ] Transactions and locks are released after both success and failure.
- [ ] Requests have appropriate timeouts and loops have explicit stopping conditions.
- [ ] Partial failures do not leave resources or incomplete persistent updates behind.

## 11. Security

- [ ] Credentials and sensitive user data are absent from logs and error messages.
- [ ] SQL values use parameters; dynamic SQL structure comes only from trusted choices.
- [ ] Tool dispatch accepts only registered operations and validated arguments.
- [ ] User/model input cannot trigger arbitrary commands or unintended file access.
- [ ] Runtime settings, databases, and real credentials stay out of version control.

## 12. Duplicate code, behavior, and data

- [ ] Check for repeated functions, copied logic, and overlapping implementations.
- [ ] Check for duplicated validation, schemas, defaults, and constants that can drift.
- [ ] Distinguish necessary interface wrappers from inconsistent copies of business logic.
- [ ] Check repeated API requests and redundant database reads/writes in one workflow.
- [ ] Check duplicate movie/keyword records, associations, and recommendation entries.
- [ ] Repeating an import, cache update, or migration does not create unintended duplicates.
- [ ] Check redundant tests while preserving useful coverage of different interfaces.
- [ ] Report duplication with concrete impact; avoid unrelated refactoring.

## 13. Redundant conditions and excessive defensive checks

- [ ] Give each validation condition a distinct purpose tied to a supported input contract or failure mode.
- [ ] Identify equivalent checks, overlapping conditions, and conditions already implied by earlier checks at the same boundary.
- [ ] Validate untrusted inputs at clear boundaries and reuse shared validators instead of copying predicates across layers.
- [ ] Let internal helpers rely on established guarantees unless they receive mutable data, have independent entry points, or cross another trust boundary.
- [ ] Distinguish justified revalidation from redundancy; document why a repeated check is needed when the reason is not obvious.
- [ ] Avoid speculative guards, fallback branches, and exception handling for states the supported workflow cannot produce.
- [ ] Do not require extra production checks solely to accommodate mocks that violate an internal function's contract.
- [ ] Report unnecessary defensive complexity separately from functional defects, and suggest the smallest simplification that preserves safety.

## Review report

- [ ] Report actionable findings by severity with precise file/line references.
- [ ] Explain the trigger, observed behavior, and expected behavior for each issue.
- [ ] Include reproducing tests or evidence where feasible.
- [ ] Summarize checks run, test results, coverage gaps, and unverified behavior.
- [ ] Separate confirmed defects from suggestions and unresolved design decisions.

Review scope: inspect and test without changing implementation files. Temporary
test artifacts must be isolated from real runtime data. Fixes require a separate
instruction; creating this checklist does not begin the review.
