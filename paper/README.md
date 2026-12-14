# Additional appendix

`additional-appendix.pdf` is a public companion compiled on 2026-12-14 from
`source/AdditionalAppendix.tex`, derived from the workspace's current
`Supplementary2027.tex`. It includes the CRC author list and explicitly states
the full image–text question identity protocol (E01).

SHA-256: `cbe9bb1240922c7520376db632f2d01352f13a16a0765cddeb726c0bb0dc0bee`.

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
