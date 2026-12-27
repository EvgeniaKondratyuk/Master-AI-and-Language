# Annotation guidelines

Tool: CVAT (app.cvat.ai), project `bentham-text-lines`, polygons only.
Export: Ultralytics YOLO Segmentation 1.0.

## Classes (in this order: the order sets the class IDs)

| ID | Label | What it covers |
|----|-------|----------------|
| 0 | `text_line` | every line of the main ink text, including headings, dates, page numbers and catchwords |
| 1 | `marginal_note` | text outside the main text column (e.g. pencil notes in the right margin), one polygon per line of the note |
| 2 | `stamp` | the library stamp, as one polygon including anything written inside it |

## Rules for `text_line`

1. One polygon per physical line of writing; a gap inside a line does not split it.
2. Follow the line closely: include the bodies of the letters and most of the
   ascenders and descenders; a long descender that reaches into the next line may be cut.
3. Text polygons (`text-line`, `marginal_note`) must not overlap or cross each other.
   Where two lines touch, split along the gap between them.
4. Markers such as "(a)" at the start of a line get their own polygon
   (note: the official ground truth merges them into the line).
5. Crossed-out words and ink blots inside a line are part of that line.
6. A dash or stroke that directly follows the last word belongs to the line;
   long filler strokes standing apart do not.
7. Words or letters inserted above a line belong to the polygon of the line below.
8. Headings, page/folio numbers, section numbers ("1.", "2.") and catchwords are
   `text-line`, each with its own polygon when it stands apart from other text.
9. Main-text lines that run under the stamp keep their full polygon (overlap with
   the stamp is allowed). Notes or numbers written inside the stamp belong to the stamp.
10. Marginal notes (left or right margin, pencil or ink): one polygon per physical
    line of the note.

## Not annotated

Isolated marks that are not text (pencil strokes, ticks, ink blots standing apart),
ruled lines, stains, holes, the paper border, empty areas.
Text from the neighbouring page that is visible at the image edge is not annotated.

## Change log

- 2026-12-20: first version.
- 2026-12-20: rules 5-10 decided on the pilot page (002_541_001).
- 2026-12-20: rules revised after page 027_029_001 (stamp overlap, section numbers, left-margin notes).