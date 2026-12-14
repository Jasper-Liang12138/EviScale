# Additional appendix

`additional-appendix.pdf` is a public companion compiled on 2026-12-14 from
`source/AdditionalAppendix.tex`, derived from the workspace's current
`Supplementary2027.tex`. It aligns replay rules, denominator disclosures and case-state descriptions with
the checked implementation and records. It includes the CRC author list and states
the full image–text question identity protocol (E01).

SHA-256: `9bbd1032bc194189715fe92aa433a0ea8bfd6830f9e302352cf41437df7bbbd4`.

The public copy uses a standalone two-column article layout. The conference
style was not modified or redistributed; the CRC files remain unchanged.
The anonymous 7-page submission PDF was deliberately excluded.
This PDF and its two case illustrations are outside the MIT code license.
Authors must confirm publication and figure permissions before release.

## Rebuild

```bash
cd paper/source
tectonic AdditionalAppendix.tex
# Review the result before copying it to ../additional-appendix.pdf.
```

Build tool: Tectonic 0.16.9. Font downloads may occur on the first build.
No undefined references or overfull boxes were reported in the final compile;
underfull text-spacing warnings remain. PDF bytes can vary with tool/font
versions. Update the archive checksum and release check after any rebuild.
