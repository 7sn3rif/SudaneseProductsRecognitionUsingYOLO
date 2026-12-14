import cv2
import numpy as np
import pandas as pd
from collections import Counter


def load_price_catalog(excel_path: str) -> dict:
    """
    Reads prices.xlsx (columns: id, name, price) and returns a lookup dictionary:
    {0: {"name": "Alfarasha tomato paste", "price": 5000.0}, ...}
    """
    df = pd.read_excel(excel_path)
    df.columns = [str(col).strip().lower() for col in df.columns]

    catalog = {}
    for _, row in df.iterrows():
        prod_id = int(row["id"])
        catalog[prod_id] = {
            "name": str(row["name"]).strip(),
            "price": float(row["price"]),
        }
    return catalog


def count_detected_products(detected_ids: list[int], catalog: dict) -> tuple[dict[int, int], float]:
    """
    Matches detected class IDs with the Excel price catalog.
    Returns:
      - item_counts: {product_id: quantity}
      - total_price: sum of (quantity * unit_price)
    """
    valid_ids = [int(pid) for pid in detected_ids if int(pid) in catalog]
    item_counts = dict(Counter(valid_ids))

    total_price = sum(
        catalog[pid]["price"] * qty for pid, qty in item_counts.items()
    )
    return item_counts, total_price


def draw_price_overlay(frame: np.ndarray, total_price: float, item_count: int) -> np.ndarray:
    """
    Draws the live total price in green on the top-left corner of the camera frame.
    """
    overlay_frame = frame.copy()

    # Subtle dark backing box so green text stays sharp against bright backgrounds
    cv2.rectangle(overlay_frame, (12, 12), (370, 88), (22, 30, 45), -1)
    cv2.rectangle(overlay_frame, (12, 12), (370, 88), (0, 255, 102), 2)

    # Green price text (BGR: 0, 255, 102)
    price_text = f"TOTAL: {total_price:,.0f} SDG"
    count_text = f"Detected Items: {item_count}"

    cv2.putText(
        overlay_frame,
        price_text,
        (24, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.95,
        (0, 255, 102),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        overlay_frame,
        count_text,
        (24, 76),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (144, 238, 144),
        1,
        cv2.LINE_AA,
    )
    return overlay_frame


def build_invoice_dataframe(item_counts: dict[int, int], catalog: dict) -> tuple[pd.DataFrame, float]:
    """
    Builds a clean invoice DataFrame and grand total from {product_id: quantity}.
    """
    rows = []
    grand_total = 0.0

    for pid in sorted(item_counts.keys()):
        qty = int(item_counts[pid])
        if qty <= 0 or pid not in catalog:
            continue
        name = catalog[pid]["name"]
        unit_price = catalog[pid]["price"]
        subtotal = unit_price * qty
        grand_total += subtotal

        rows.append(
            {
                "ID": pid,
                "Product": name,
                "Qty": qty,
                "Unit Price (SDG)": f"{unit_price:,.0f}",
                "Subtotal (SDG)": f"{subtotal:,.0f}",
            }
        )

    invoice_df = pd.DataFrame(rows)
    return invoice_df, grand_total