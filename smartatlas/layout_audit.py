"""Rendered-geometry checks for text overflow in generated atlas figures."""

from __future__ import annotations

from matplotlib.text import Text


def audit_figure_text(fig, tolerance_px=2.0):
    """Check page bounds and text whose anchor belongs to a card rectangle."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    page = fig.bbox
    cards = []
    for patch in fig.patches:
        box = patch.get_window_extent(renderer)
        if box.width > 100 and box.height > 30:
            cards.append(box)
    overflows = []
    checked_card_text = 0
    for text in fig.findobj(Text):
        if not text.get_visible() or not text.get_text().strip():
            continue
        box = text.get_window_extent(renderer)
        if box.x0 < page.x0 - tolerance_px or box.x1 > page.x1 + tolerance_px:
            overflows.append({"type": "page", "text": text.get_text()[:100],
                              "bbox": [box.x0, box.y0, box.x1, box.y1]})
        if box.y0 < page.y0 - tolerance_px or box.y1 > page.y1 + tolerance_px:
            overflows.append({"type": "page", "text": text.get_text()[:100],
                              "bbox": [box.x0, box.y0, box.x1, box.y1]})
        for card in cards:
            anchor = text.get_window_extent(renderer)
            position = text.get_position()
            # Figure-level card text uses figure-fraction coordinates.
            if getattr(text, "_transform", None) == fig.transFigure:
                x, y = position[0] * page.width, position[1] * page.height
            else:
                x, y = anchor.x0, anchor.y0
            if card.x0 <= x <= card.x1 and card.y0 <= y <= card.y1:
                checked_card_text += 1
                if (box.x0 < card.x0 - tolerance_px or box.x1 > card.x1 + tolerance_px or
                        box.y0 < card.y0 - tolerance_px or box.y1 > card.y1 + tolerance_px):
                    overflows.append({"type": "card", "text": text.get_text()[:100],
                                      "bbox": [box.x0, box.y0, box.x1, box.y1],
                                      "card": [card.x0, card.y0, card.x1, card.y1]})
                break
    return {"text_objects_checked": len(fig.findobj(Text)),
            "card_text_checked": checked_card_text,
            "overflows": overflows}
