# Release Notes

This document summarizes updates for the latest minor release.

## Highlights

- Improved parser accuracy for nested expressions.
- Added clearer diagnostic messages with exact line numbers.
- Reduced memory usage on large input files.

## Verification

Run the test suite after installing dependencies:

```bash
pytest -q
```

Every check runs locally without external API credentials.
For inline math such as $\sin(x) \leq 1$, no extra configuration is needed.
