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

1. One polygon per physical line of writing.
2. Follow the line closely: include the bodies of the letters and most of the
   ascenders and descenders; a long descender that reaches into the next line may be cut.
3. Polygons must not overlap or cross. Where two lines touch, split along the gap between them.
4. Markers such as "(a)" at the start of a line get their own polygon.
5. Crossed-out words are part of the line they are written on.
6. A dash or stroke that directly follows the last word belongs to the line;
   long filler strokes standing apart do not.
7. Words inserted above a line belong to the polygon of the line below.
8. A gap inside a physical line does not split it: one polygon per line.
9. Text written inside or under the stamp is part of the stamp.
10. Marginal notes: one polygon per physical line of the note; isolated pencil marks that are not text are not annotated.

## Not annotated

Ruled lines of the paper, stains, holes, the paper border, empty areas.

## Change log

- 2026-12-20: first version.