# Design Ideas (for later)

Design improvements to implement after the current analysis features are done.
Not yet implemented — recorded here so they are not forgotten.

1. **Continuous Corners** — smooth corner continuity (squircle-style radii) instead of plain rounded rectangles.
2. **Dynamic Type** — respect the user's OS font-size setting so text scales; avoid hard-coded sizes.
3. **Rolling Numbers** — animated odometer-style transitions when metrics change value.
4. **Symbol Replacement** — swap text/icons for the platform's native symbol set where appropriate (e.g. SF Symbols equivalents).
5. **Haptic Feedback** — subtle haptics on key interactions (analysis complete, selection changes).
6. **System Colours** — use system semantic colours (with dark/light support) instead of fixed hex values.
7. **Tap targets at least 44 pixels** — ensure every interactive element meets the 44px minimum touch target.
8. **Materials** — layered material surfaces (glass/blur depth) instead of flat backgrounds.
9. **Half Sheets** — bottom sheet panels for detail views instead of inline expansion.