# Harness Runtime Constraints

- Run repository tools through the pinned Nix development environment.
- Keep task scope explicit and repository-relative.
- Bind evidence to the exact base revision and checked content.
- Treat reported results without captured command output as unverified.
- Keep Goal and accepted product state outside worker-owned task edits.
- Use the narrowest owner card that covers every changed source root.
