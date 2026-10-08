# Harness Runtime Constraints

- Run repository tools through the pinned Nix development environment.
- Keep task scope explicit and repository-relative.
- Bind evidence to the exact base revision and checked content.
- Treat reported results without captured command output as unverified.
- Keep the repo goal and accepted product state outside worker-owned repo task edits.
- Select a lead owner for the outcome; owner cards route expertise and do not restrict task paths.
- Derive leaf scope from actual source, regression tests and build registration, including cross-owner changes.
- Parent integration inherits descendant scopes. Shared files require ordered tasks or disjoint scopes.
- Replan an inactive task or hand off its active attempt before changing scope or acceptance.
