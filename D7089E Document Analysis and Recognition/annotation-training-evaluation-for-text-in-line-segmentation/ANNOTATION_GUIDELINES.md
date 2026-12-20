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
6. Short underlines and dashes that touch the text belong to the line; long ruled filler lines do not.
7. Words inserted above a line: TO DECIDE after checking the test pages.

## Not annotated

Ruled lines of the paper, stains, holes, the paper border, empty areas.

## Change log

- 2026-12-20: first version.